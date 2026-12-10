"""Infrastructure classification for verdict-bearing adequacy probes."""

import os
import subprocess
import tempfile
import unittest
import pytest
from typing import Any, cast
from unittest import mock

from src.verification import engine as engine_module


VerificationEngine = engine_module.VerificationEngine
admit_c_quad = engine_module.admit_c_quad


_CODE = "int f(int x){return x+1;}"
_TESTBENCH = (
    "#include <assert.h>\n"
    "int main(void){assert(f(1)==2);assert(f(4)==5);return 0;}"
)


def _verification(
    *, success: bool, failure_kind: str | None = None, error: str = ""
) -> dict:
    return {
        "success": success,
        "layers": {"static_analysis": True, "compilation": True, "execution": True} if success else {},
        "failure_kind": failure_kind,
        "errors": [error] if error else [],
    }


@pytest.mark.parametrize("noop", [False, True])
@pytest.mark.parametrize("oracle", [
    None, [], "passed", {},
    {"success": "false", "errors": []},
    {"success": 1, "errors": []},
    {"success": True, "errors": []},
    {"success": True, "errors": [], "layers": {"static_analysis": True, "compilation": True, "execution": False}},
    {"success": False, "failure_kind": "testbench_rejection", "layers": []},
    {"success": False, "failure_kind": [], "errors": []},
    {"success": False, "failure_kind": "infrastructure_timeout", "errors": None},
    {"success": False, "failure_kind": "testbench_rejection", "errors": "broken"},
    {"success": False, "failure_kind": "testbench_rejection", "errors": [None]},
    {**_verification(success=True), "failure_kind": "testbench_rejection"},
])
def test_secondary_oracle_contract_failure_is_not_semantic_evidence(noop, oracle):
    result = _run_secondary_oracle(noop, oracle)
    assert result["conclusive"] is False
    assert result["failure_kind"] == "infrastructure_error"
    assert "Oracle result contract" in " ".join(result["errors"])
    assert "unprobeable_target" not in result


def _run_secondary_oracle(noop, oracle):
    verifier = VerificationEngine(container_mode=False)
    with (
        mock.patch.object(verifier, "_verdict_toolchain", return_value=("host", "gcc")),
        mock.patch.object(verifier, "_code_prototypes", return_value="void f(int x);" if noop else "int f(int x);"),
        mock.patch.object(verifier, "_checked_user_types", return_value=""),
        mock.patch.object(engine_module, "_const_stubs", return_value=None if noop else {"0": "stub"}),
        mock.patch.object(engine_module, "_noop_stubs", return_value="noop-stub"),
        mock.patch.object(verifier, "verify_c_code", return_value=oracle),
    ):
        return verifier.verify_testbench_discriminates(_CODE, _TESTBENCH)


@pytest.mark.parametrize("noop", [False, True])
@pytest.mark.parametrize("oracle,expected", [
    (_verification(success=True), {"conclusive": True, "discriminates": False}),
    (_verification(success=False, failure_kind="testbench_rejection"),
     {"conclusive": True, "discriminates": True}),
    (_verification(success=False, failure_kind="compilation"),
     {"conclusive": False, "unprobeable_target": True}),
    (_verification(success=False, failure_kind="infrastructure_timeout"),
     {"conclusive": False, "failure_kind": "infrastructure_timeout"}),
])
def test_secondary_oracle_valid_outcomes_unchanged(noop, oracle, expected):
    result = _run_secondary_oracle(noop, oracle)
    for key, value in expected.items():
        assert result[key] == value
    if "failure_kind" not in expected:
        assert "failure_kind" not in result


class TestConstantStubInfrastructureClassification(unittest.TestCase):
    def test_completed_witness_dominates_prior_malformed_result(self):
        result = self._run([{"success": "false"}, _verification(success=True)])
        self.assertTrue(result["conclusive"])
        self.assertFalse(result["discriminates"])
        self.assertNotIn("failure_kind", result)

    def _run(self, results: list[dict]) -> dict:
        engine = VerificationEngine(container_mode=False)
        with (
            mock.patch.object(
                engine, "_verdict_toolchain", return_value=("host", "gcc")
            ),
            mock.patch.object(
                engine, "_code_prototypes", return_value="int f(int x);"
            ),
            mock.patch.object(engine, "_checked_user_types", return_value=""),
            mock.patch.object(
                engine_module,
                "_const_stubs",
                return_value={"0": "stub-zero", "1": "stub-one"},
            ),
            mock.patch.object(engine, "verify_c_code", side_effect=results),
        ):
            return engine.verify_testbench_discriminates(_CODE, _TESTBENCH)

    def test_timeout_dominates_partial_stub_rejection(self):
        result = self._run(
            [
                _verification(
                    success=False,
                    failure_kind="testbench_rejection",
                    error="constant zero rejected",
                ),
                _verification(
                    success=False,
                    failure_kind="infrastructure_timeout",
                    error="sandbox deadline",
                ),
            ]
        )

        self.assertFalse(result["conclusive"], result)
        self.assertEqual(result["failure_kind"], "infrastructure_timeout")
        self.assertNotIn("unprobeable_target", result)

    def test_generic_error_dominates_timeout(self):
        result = self._run(
            [
                _verification(
                    success=False,
                    failure_kind="infrastructure_timeout",
                    error="sandbox deadline",
                ),
                _verification(
                    success=False,
                    failure_kind="infrastructure_error",
                    error="daemon unavailable",
                ),
            ]
        )

        self.assertFalse(result["conclusive"], result)
        self.assertEqual(result["failure_kind"], "infrastructure_error")

    def test_completed_semantic_witness_dominates_prior_timeout(self):
        result = self._run(
            [
                _verification(
                    success=False,
                    failure_kind="infrastructure_timeout",
                    error="sandbox deadline",
                ),
                _verification(success=True),
            ]
        )

        self.assertTrue(result["conclusive"], result)
        self.assertFalse(result["discriminates"], result)
        self.assertNotIn("failure_kind", result)

    def test_noop_timeout_is_not_an_unprobeable_signature(self):
        engine = VerificationEngine(container_mode=False)
        with (
            mock.patch.object(
                engine, "_verdict_toolchain", return_value=("host", "gcc")
            ),
            mock.patch.object(
                engine, "_code_prototypes", return_value="void f(int x);"
            ),
            mock.patch.object(engine, "_checked_user_types", return_value=""),
            mock.patch.object(engine_module, "_const_stubs", return_value=None),
            mock.patch.object(
                engine_module, "_noop_stubs", return_value="noop-stub"
            ),
            mock.patch.object(
                engine,
                "verify_c_code",
                return_value=_verification(
                    success=False,
                    failure_kind="infrastructure_timeout",
                    error="sandbox deadline",
                ),
            ),
        ):
            result = engine.verify_testbench_discriminates(_CODE, _TESTBENCH)

        self.assertFalse(result["conclusive"], result)
        self.assertEqual(result["failure_kind"], "infrastructure_timeout")
        self.assertNotIn("unprobeable_target", result)

    def test_prototype_discovery_exception_preserves_infrastructure_kind(self):
        engine = VerificationEngine(container_mode=False)
        cases = (
            (
                subprocess.TimeoutExpired(["gcc"], 30),
                "infrastructure_timeout",
            ),
            (OSError("spawn failed"), "infrastructure_error"),
        )
        for exception, failure_kind in cases:
            with (
                self.subTest(failure_kind=failure_kind),
                mock.patch.object(
                    engine, "_verdict_toolchain", return_value=("host", "gcc")
                ),
                mock.patch.object(
                    engine, "_code_prototypes", side_effect=exception
                ),
            ):
                result = engine.verify_testbench_discriminates(
                    _CODE, _TESTBENCH
                )

            self.assertFalse(result["conclusive"], result)
            self.assertEqual(result["failure_kind"], failure_kind)


class TestCollapseProbeInfrastructureClassification(unittest.TestCase):
    def test_boolean_parameters_receive_distinct_representable_values(self):
        import re
        cases = [
            ("_Bool x", ["x"], "x", lambda x: int(bool(x)), True),
            ("const _Bool x", ["x"], "!x", lambda x: int(not x), True),
            ("_Bool x", ["x"], "1", lambda x: 1, False),
            ("_Bool x, _Bool y", ["x", "y"], "x != y",
             lambda x, y: int(bool(x) != bool(y)), True),
            ("_Bool x, int y", ["x", "y"], "x ? y : 0",
             lambda x, y: y if x else 0, True),
        ]
        verifier = VerificationEngine(container_mode=False)
        completed = subprocess.CompletedProcess(["gcc"], 0, "", "")
        for params, names, expression, reference, expected in cases:
            with self.subTest(params=params, expression=expression), tempfile.TemporaryDirectory() as td:
                def run(*_args, **_kwargs):
                    with open(os.path.join(td, "pert.c")) as handle:
                        harness = handle.read()
                    calls = re.findall(r"f\(([\d, ]+)\)", harness)
                    points = [list(map(int, call.split(","))) for call in calls]
                    for index, typestr in enumerate(engine_module._param_type_strs(params)):
                        if "_Bool" in typestr:
                            self.assertEqual({point[index] for point in points}, {0, 1})
                        else:
                            self.assertEqual({point[index] for point in points}, {2 + index, 9 + index})
                    output = "".join("00" * 8 + f" {reference(*point)}\n" for point in points)
                    return (0, output, "", "completed")

                with (
                    mock.patch.object(engine_module.os, "urandom", return_value=b"\0" * 8),
                    mock.patch.object(verifier, "_code_prototypes", return_value=f"int f({params});"),
                    mock.patch.object(verifier, "_compile_candidate_object_isolated", return_value=completed),
                    mock.patch.object(verifier, "_trap_include_flags", return_value=[]),
                    mock.patch.object(verifier, "_gcc_run", return_value=completed),
                    mock.patch.object(verifier, "_safe_run_binary", side_effect=run),
                ):
                    observed = verifier._function_output_varies(
                        f"int f({params}){{return {expression};}}",
                        ("int", "f", params, names), "gcc", False, td)
                self.assertIs(observed, expected)

    def test_finite_invariance_does_not_prove_parameter_independence(self):
        # Trusted sign-predicate model; all compiler/execution boundaries are inert.
        verifier = VerificationEngine(container_mode=False)
        completed = subprocess.CompletedProcess(["gcc"], 0, "", "")
        with tempfile.TemporaryDirectory() as td:
            def run(*_args, **_kwargs):
                with open(os.path.join(td, "pert.c")) as handle:
                    harness = handle.read()
                import re
                points = [int(value) for value in re.findall(r"f\((\d+)\)", harness)]
                self.assertEqual(points, [2, 9, 9])
                values = [int(x < 0) for x in points]
                self.assertEqual(values, [0, 0, 0])
                self.assertNotEqual(int(-1 < 0), values[0])
                output = "".join("00" * 8 + f" {v}\n" for v in values)
                return (0, output, "", "completed")

            with (
                mock.patch.object(engine_module.os, "urandom", return_value=b"\0" * 8),
                mock.patch.object(verifier, "_code_prototypes", return_value="int f(int x);"),
                mock.patch.object(verifier, "_compile_candidate_object_isolated", return_value=completed),
                mock.patch.object(verifier, "_trap_include_flags", return_value=[]),
                mock.patch.object(verifier, "_gcc_run", return_value=completed),
                mock.patch.object(verifier, "_safe_run_binary", side_effect=run),
            ):
                varies = verifier._function_output_varies(
                    "int f(int x){return x < 0;}",
                    ("int", "f", "int x", ["x"]), "gcc", False, td)
        self.assertIs(varies, False)
        result = self._run_trap(True, varies)
        self.assertFalse(result["discriminates"])
        message = " ".join(result["errors"])
        self.assertNotIn("ignores its parameters", message)
        self.assertIn("sampled inputs", message)

    def test_perturbation_requires_complete_numeric_observations(self):
        cases = [([], "infrastructure_error"), (["3"], "infrastructure_error"),
                 (["3", "3"], "infrastructure_error"),
                 (["3"] * 5, "infrastructure_error"),
                 (["3", "3", "bad", "3"], "infrastructure_error"),
                 (["3", "3", "", "3"], "infrastructure_error"),
                 (["3"] * 4, False), (["3", "3", "4", "3"], True),
                 (["-3", "0", "4", "3"], True)]
        verifier = VerificationEngine(container_mode=False)
        completed = subprocess.CompletedProcess(["gcc"], 0, "", "")
        for values, expected in cases:
            output = "candidate noise\n" + "".join("00" * 8 + " " + v + "\n" for v in values)
            with (
                self.subTest(values=values), tempfile.TemporaryDirectory() as td,
                mock.patch.object(engine_module.os, "urandom", return_value=b"\0" * 8),
                mock.patch.object(verifier, "_code_prototypes", return_value="int f(int x,int y);"),
                mock.patch.object(verifier, "_compile_candidate_object_isolated", return_value=completed),
                mock.patch.object(verifier, "_trap_include_flags", return_value=[]),
                mock.patch.object(verifier, "_gcc_run", return_value=completed),
                mock.patch.object(verifier, "_safe_run_binary", return_value=(0, output, "", "completed")),
            ):
                actual = verifier._function_output_varies(
                    "int f(int x,int y){return x+y;}",
                    ("int", "f", "int x,int y", ["x", "y"]), "gcc", False, td)
                self.assertEqual(actual, expected)

    @staticmethod
    def _include_flags(directory: str, *_args) -> list[str]:
        os.makedirs(os.path.join(directory, "tbinc"), exist_ok=True)
        return []

    def _run_trap(
        self, collapse_result: Any, varies_result: Any = True
    ) -> dict:
        engine = VerificationEngine(container_mode=False)
        target = ("int", "f", "int x", ["x"])
        with (
            mock.patch.object(
                engine, "_verdict_toolchain", return_value=("host", "gcc")
            ),
            mock.patch.object(engine, "_trap_targets", return_value=[target]),
            mock.patch.object(
                engine, "_collapse_trap_passes", return_value=collapse_result
            ),
            mock.patch.object(
                engine, "_function_output_varies", return_value=varies_result
            ),
        ):
            return engine.verify_testbench_discriminates_trap(_CODE, _TESTBENCH)

    def test_collapse_timeout_remains_timeout(self):
        result = self._run_trap("infrastructure_timeout")

        self.assertFalse(result["conclusive"], result)
        self.assertEqual(result["failure_kind"], "infrastructure_timeout")

    def test_collapse_error_remains_error(self):
        result = self._run_trap("infrastructure_error")

        self.assertFalse(result["conclusive"], result)
        self.assertEqual(result["failure_kind"], "infrastructure_error")

    def test_perturbation_timeout_is_not_parameter_variation(self):
        result = self._run_trap(True, "infrastructure_timeout")

        self.assertFalse(result["conclusive"], result)
        self.assertEqual(result["failure_kind"], "infrastructure_timeout")

    def test_target_discovery_exception_preserves_infrastructure_kind(self):
        engine = VerificationEngine(container_mode=False)
        cases = (
            (
                subprocess.TimeoutExpired(["gcc"], 30),
                "infrastructure_timeout",
            ),
            (OSError("spawn failed"), "infrastructure_error"),
        )
        for exception, failure_kind in cases:
            with (
                self.subTest(failure_kind=failure_kind),
                mock.patch.object(
                    engine, "_verdict_toolchain", return_value=("host", "gcc")
                ),
                mock.patch.object(engine, "_trap_targets", side_effect=exception),
            ):
                result = engine.verify_testbench_discriminates_trap(
                    _CODE, _TESTBENCH
                )

            self.assertFalse(result["conclusive"], result)
            self.assertEqual(result["failure_kind"], failure_kind)

    def test_collapse_runner_preserves_exact_runtime_status(self):
        engine = VerificationEngine(container_mode=False)
        target = ("void", "f", "int x", ["x"])
        completed = subprocess.CompletedProcess(["gcc"], 0, "", "")
        for failure_kind in ("infrastructure_timeout", "infrastructure_error"):
            with (
                self.subTest(failure_kind=failure_kind),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(
                    engine,
                    "_compile_candidate_object_isolated",
                    return_value=completed,
                ),
                mock.patch.object(
                    engine, "_code_prototypes", return_value="void f(int x);"
                ),
                mock.patch.object(
                    engine,
                    "_trap_include_flags",
                    side_effect=self._include_flags,
                ),
                mock.patch.object(engine, "_gcc_run", return_value=completed),
                mock.patch.object(
                    engine,
                    "_safe_run_binary",
                    return_value=(None, "", "", failure_kind),
                ),
                mock.patch.object(engine_module.shutil, "copyfile"),
            ):
                result = engine._collapse_trap_passes(
                    _CODE, _TESTBENCH, [target], "gcc", False, td
                )

            self.assertEqual(result, failure_kind)

    def test_completed_sample_failure_is_inconclusive_not_infrastructure(self):
        engine = VerificationEngine(container_mode=False)
        target = ("void", "f", "int x", ["x"])
        completed = subprocess.CompletedProcess(["gcc"], 0, "", "")
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(
                engine,
                "_compile_candidate_object_isolated",
                return_value=completed,
            ),
            mock.patch.object(
                engine, "_code_prototypes", return_value="void f(int x);"
            ),
            mock.patch.object(
                engine,
                "_trap_include_flags",
                side_effect=self._include_flags,
            ),
            mock.patch.object(engine, "_gcc_run", return_value=completed),
            mock.patch.object(
                engine,
                "_safe_run_binary",
                return_value=(1, "", "sample-specific failure", "completed"),
            ),
            mock.patch.object(engine_module.shutil, "copyfile"),
        ):
            result = engine._collapse_trap_passes(
                _CODE, _TESTBENCH, [target], "gcc", False, td
            )

        self.assertIsNone(result)

    def test_collapse_compile_timeout_remains_timeout(self):
        engine = VerificationEngine(container_mode=False)
        target = ("void", "f", "int x", ["x"])
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            engine,
            "_compile_candidate_object_isolated",
            side_effect=subprocess.TimeoutExpired(["gcc"], 30),
        ):
            result = engine._collapse_trap_passes(
                _CODE, _TESTBENCH, [target], "gcc", False, td
            )

        self.assertEqual(result, "infrastructure_timeout")

    def test_perturbation_runner_preserves_exact_runtime_status(self):
        engine = VerificationEngine(container_mode=False)
        target = ("int", "f", "int x", ["x"])
        completed = subprocess.CompletedProcess(["gcc"], 0, "", "")
        for failure_kind in ("infrastructure_timeout", "infrastructure_error"):
            with (
                self.subTest(failure_kind=failure_kind),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(
                    engine,
                    "_compile_candidate_object_isolated",
                    return_value=completed,
                ),
                mock.patch.object(
                    engine, "_code_prototypes", return_value="int f(int x);"
                ),
                mock.patch.object(
                    engine,
                    "_trap_include_flags",
                    side_effect=self._include_flags,
                ),
                mock.patch.object(engine, "_gcc_run", return_value=completed),
                mock.patch.object(
                    engine,
                    "_safe_run_binary",
                    return_value=(None, "", "", failure_kind),
                ),
            ):
                result = engine._function_output_varies(
                    _CODE, target, "gcc", False, td
                )

            self.assertEqual(result, failure_kind)


@pytest.mark.parametrize("stage", ["collapse", "variation"])
@pytest.mark.parametrize("status", [0, 1, 0.0, 1.0, "false", "true", "unknown", "", [], {}])
def test_malformed_collapse_status_is_infrastructure(stage, status):
    runner = TestCollapseProbeInfrastructureClassification()
    result = runner._run_trap(status) if stage == "collapse" else runner._run_trap(True, status)
    assert result["conclusive"] is False
    assert result["failure_kind"] == "infrastructure_error"


@pytest.mark.parametrize("status", ["unobserved_target:", "unobserved_target:foreign"])
def test_unobserved_target_must_name_a_discovered_target(status):
    result = TestCollapseProbeInfrastructureClassification()._run_trap(status)
    assert result["conclusive"] is False
    assert result["failure_kind"] == "infrastructure_error"


@pytest.mark.parametrize("collapse,varies,conclusive,discriminates", [
    (None, True, False, True), (False, True, True, True),
    (True, None, False, True), (True, True, True, True),
    (True, False, True, False), ("unobserved_target:f", True, True, False),
])
def test_valid_collapse_status_controls(collapse, varies, conclusive, discriminates):
    result = TestCollapseProbeInfrastructureClassification()._run_trap(collapse, varies)
    assert result["conclusive"] is conclusive
    assert result["discriminates"] is discriminates
    assert "failure_kind" not in result


class _AdmissionVerifier:
    require_distinct_outputs = False

    def __init__(self, discrimination: dict, trap: dict):
        self.discrimination = discrimination
        self.trap = trap
        self.trap_calls = 0

    def verify_c_code(self, _code: str, _testbench: str) -> dict:
        return {**_verification(success=True),
                "layers": {"static_analysis": True, "compilation": True, "execution": True}}

    def verify_testbench_discriminates(self, _code: str, _testbench: str) -> dict:
        return self.discrimination

    def verify_testbench_discriminates_trap(
        self, _code: str, _testbench: str
    ) -> dict:
        self.trap_calls += 1
        return self.trap


class TestAdmissionProbeInfrastructureClassification(unittest.TestCase):
    @staticmethod
    def _infra(kind: str) -> dict:
        return {
            "discriminates": True,
            "conclusive": False,
            "errors": ["probe unavailable"],
            "failure_kind": kind,
        }

    @staticmethod
    def _clear() -> dict:
        return {"discriminates": True, "conclusive": True, "errors": []}

    def _admit(self, verifier: _AdmissionVerifier) -> dict:
        return admit_c_quad(
            cast(VerificationEngine, verifier),
            {
                "code": _CODE,
                "testbench": _TESTBENCH,
                "reasoning": (
                    "The function adds one to the supplied signed integer and "
                    "the testbench checks two distinct in-range inputs."
                ),
            },
        )

    def test_constant_probe_timeout_short_circuits_as_infrastructure(self):
        verifier = _AdmissionVerifier(
            self._infra("infrastructure_timeout"), self._clear()
        )

        result = self._admit(verifier)

        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"]["failure_kind"], "infrastructure_timeout"
        )
        self.assertEqual(verifier.trap_calls, 0)

    def test_collapse_probe_error_returns_exact_infrastructure_kind(self):
        verifier = _AdmissionVerifier(
            self._clear(), self._infra("infrastructure_error")
        )

        result = self._admit(verifier)

        self.assertFalse(result["admitted"], result)
        self.assertEqual(
            result["verification"]["failure_kind"], "infrastructure_error"
        )


if __name__ == "__main__":
    unittest.main()
