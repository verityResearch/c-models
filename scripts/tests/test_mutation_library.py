"""Tests for scripts/mutation_library.py — iter-2 axis B Phase 1a + Phase 1b.

Phase 1a covers (originals):
  * Iter-2 taxonomy frozenset boundary (6 modes; adding outside requires audit)
  * Registry: implemented vs unimplemented modes
  * OffByOneMutator + WrongArithmeticOpMutator oracle output shapes
  * Universal admit-False gate (check-1 structural pre-check)
  * gen_via_mutation_lib end-to-end: produces TestEntry dicts with polarity='negative'
  * Unknown mode raises (not silent pass)
  * Family-side integration: family_clamp.gen_negatives produces valid negatives

Phase 1b adds (per lead's mutate_code contract approval T16:30Z):
  * Mutator.mutate_code Protocol method
  * OffByOneMutator.mutate_code applies +1 to ALL returns (uniform off-by-one)
  * WrongArithmeticOpMutator.mutate_code swaps first `+`↔`*` operator
  * _UnimplementedMutator.mutate_code raises (parity with mutate_oracle gating)
  * FamilyContext.code_mutation_hooks override path
  * Check-(2) oracle↔code parity gate (compile+run when gcc present;
    LOUD-skip when absent)
  * Check-(3) full admit_c_quad round-trip gate (LOUD-skip when env absent;
    require_admit_c_quad=True raises on env-absent rather than skipping)
  * GenTelemetry LOUD-counted emit/skip telemetry
  * TestEntry.code field carries buggy code on negatives (verified_admitted=False)
  * Positives MUST NOT carry code (sample_test_entry validation)
"""
import os
import sys
from collections.abc import Mapping

import pytest


@pytest.mark.parametrize("kind", [
    "infrastructure_error", "infrastructure_timeout", "unsupported", "quarantine",
    "unknown", None, [],
])
def test_admit_negative_requires_semantic_rejection(monkeypatch, kind):
    from types import SimpleNamespace
    import mutation_library as lib
    result = {"admitted": False, "verification": {"success": False, "failure_kind": kind}}
    monkeypatch.setattr(lib, "admit_c_quad_available", lambda: True)
    monkeypatch.setattr(lib, "_activate_strict_engine", lambda: SimpleNamespace(
        VerificationEngine=lambda **kwargs: SimpleNamespace(), admit_c_quad=lambda *args: result))
    passed, reason = lib._verify_admit_c_quad_rejects({})
    assert passed is False
    assert reason.startswith("unproven-admit-rejection")


@pytest.mark.parametrize("result", [
    False, {"admitted": False},
    {"admitted": False, "verification": {"success": True, "failure_kind": "compilation"}},
    {"admitted": False, "verification": {"success": 0, "failure_kind": "compilation"}},
    {}, None,
])
def test_admit_negative_requires_complete_verdict(monkeypatch, result):
    from types import SimpleNamespace
    import mutation_library as lib
    monkeypatch.setattr(lib, "admit_c_quad_available", lambda: True)
    monkeypatch.setattr(lib, "_activate_strict_engine", lambda: SimpleNamespace(
        VerificationEngine=lambda **kwargs: SimpleNamespace(), admit_c_quad=lambda *args: result))
    assert lib._verify_admit_c_quad_rejects({})[0] is False


@pytest.mark.parametrize("kind", ["compilation", "testbench_rejection", "reasoning_rejected"])
def test_admit_negative_preserves_proven_rejection(monkeypatch, kind):
    from types import SimpleNamespace
    import mutation_library as lib
    contract = lib._activate_strict_engine()._oracle_result_contract_error
    result = {"admitted": False, "verification": {"success": False, "failure_kind": kind}}
    monkeypatch.setattr(lib, "admit_c_quad_available", lambda: True)
    monkeypatch.setattr(lib, "_activate_strict_engine", lambda: SimpleNamespace(
        VerificationEngine=lambda **kwargs: SimpleNamespace(), admit_c_quad=lambda *args: result,
        _oracle_result_contract_error=contract))
    assert lib._verify_admit_c_quad_rejects({}) == (True, "rejected-as-expected")


@pytest.mark.parametrize("extra", [
    {"errors": "timeout"}, {"errors": [None]},
    {"layers": []}, {"layers": {"execution": "false"}},
])
def test_admit_negative_rejects_malformed_evidence(monkeypatch, extra):
    from types import SimpleNamespace
    import mutation_library as lib
    contract = lib._activate_strict_engine()._oracle_result_contract_error
    result = {"admitted": False, "verification": {
        "success": False, "failure_kind": "compilation", **extra}}
    monkeypatch.setattr(lib, "admit_c_quad_available", lambda: True)
    monkeypatch.setattr(lib, "_activate_strict_engine", lambda: SimpleNamespace(
        VerificationEngine=lambda **kwargs: SimpleNamespace(), admit_c_quad=lambda *args: result,
        _oracle_result_contract_error=contract))
    passed, reason = lib._verify_admit_c_quad_rejects({})
    assert passed is False
    assert reason.startswith("unproven-admit-rejection")

# Wire imports (same shape as other scripts/tests/ modules)
def test_mutation_admission_explicitly_requires_sandbox(monkeypatch):
    from types import SimpleNamespace
    import mutation_library as lib
    calls = []
    monkeypatch.setenv("STRICT_C_SANDBOX", "off")
    monkeypatch.setattr(lib, "admit_c_quad_available", lambda: True)
    def make_engine(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()
    monkeypatch.setattr(lib, "_activate_strict_engine", lambda: SimpleNamespace(
        VerificationEngine=make_engine,
        admit_c_quad=lambda *args: {
            "admitted": False,
            "verification": {"success": False, "failure_kind": "infrastructure_error"},
        }))
    assert lib._verify_admit_c_quad_rejects({})[0] is False
    assert calls == [{
        "container_mode": True, "container_image": lib._MUTATION_IMAGE,
        "exec_timeout": 5, "docker_timeout": 60, "exec_cpus": "1", "exec_memory": "512m",
    }]


_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

import mutation_library as mlib


@pytest.fixture(autouse=True)
def require_docker_for_real_mutation_transport(monkeypatch):
    """Only real transport tests need Docker; mocked transport remains exercised."""
    original = mlib._mutation_sandbox
    def checked():
        if mlib.shutil.which("docker") is None:
            pytest.skip("real mutation transport requires Docker; no host fallback")
        return original()
    monkeypatch.setattr(mlib, "_mutation_sandbox", checked)

from mutation_library import (
    FamilyContext, GenTelemetry, ITER_2_FAILURE_MODES, MUTATORS,
    MissingBoundsCheckMutator, MissingInputValidationMutator, OffByOneMutator,
    SignedOverflowMutator, TypeUnsafeCastMutator,
    WrongArithmeticOpMutator, gcc_available, gen_via_mutation_lib, is_implemented,
    narrow_entry_return_expressions, remove_floor_mod_input_normalization,
    scale_entry_return_expressions,
)
from sample_test_entry import TestEntry

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch
import subprocess

from mutation_library import _MutationSandbox as MutationSandbox
from mutation_library import _MUTATION_IMAGE as VERIFIER_IMAGE_ID


class MutationSandboxTests(TestCase):
    def test_production_helpers_use_folded_transport(self):
        calls = []
        def run(argv, **kwargs):
            calls.append(argv)
            compile_call = argv[0] == "gcc"
            return subprocess.CompletedProcess(
                argv, 0 if compile_call else 1, "",
                "runtime error: signed integer overflow:")
        fake = SimpleNamespace(temporary_directory=__import__("tempfile").TemporaryDirectory, run=run)
        with patch.object(mlib, "_mutation_sandbox", return_value=fake), patch.object(
                mlib, "_resolved_gcc", return_value="gcc"), patch.object(
                mlib.subprocess, "run", side_effect=AssertionError("host subprocess forbidden")):
            self.assertEqual(mlib._compile_and_run_many(
                "int f(int x){return x;}", (1,), "f", gcc_bin="gcc"), [None])
            passed, _ = mlib._verify_sanitizer_evidence(
                "int f(int x){return x+1;}", (2147483647,), "f",
                signature="int f(int x)",
                diagnostic_fragments=("runtime error: signed integer overflow:",),
                evidence_label="overflow")
            self.assertTrue(passed)
        self.assertEqual(len(calls), 4)

    def setUp(self):
        self.verifier = SimpleNamespace(container_mode=True, container_image=VERIFIER_IMAGE_ID,
            _HARDENED_ISOLATION_FLAGS=['--network=none', '--read-only', '--cap-drop=ALL',
                                      '--security-opt=no-new-privileges', '-u', '65534:65534'],
            _docker_owner_args=lambda: ['--label', 'test-owner'],
            _compile_container=Mock(return_value=(['docker', 'run', VERIFIER_IMAGE_ID, 'gcc'], 'compile-owned')),
            _communicate_capped=Mock(return_value=('4\n', '', False, False)),
            _docker_kill=Mock())
        self.sandbox = MutationSandbox(self.verifier)

    def compile(self, root, popen):
        (root/'mod.c').write_text('not executed')
        (root/'drv.c').write_text('not compiled')
        def spawn(*args, **kwargs):
            (root/'a.out').write_bytes(b'not executable')
            process = MagicMock(returncode=0)
            process.__enter__.return_value = process
            return process
        popen.side_effect = spawn
        return self.sandbox.run(['gcc', *self.sandbox.FLAGS, str(root/'drv.c'), '-o', str(root/'a.out')],
                                capture_output=True, timeout=10)

    def test_compile_and_run_use_owned_docker_and_cleanup(self):
        with self.sandbox.temporary_directory() as directory, patch(
                'mutation_library.subprocess.Popen') as popen:
            root = Path(directory)
            self.assertEqual(self.compile(root, popen).returncode, 0)
            self.verifier._compile_container.assert_called_once_with(
                directory, ['gcc', *self.sandbox.FLAGS, 'drv.c', '-o', 'a.out'])
            popen.side_effect = None
            process = MagicMock(returncode=0)
            process.__enter__.return_value = process
            popen.return_value = process
            result = self.sandbox.run([str(root/'a.out'), '0'], capture_output=True,
                                      text=True, timeout=5, env={**self.sandbox.SANITIZER_ENV, 'SECRET': 'not-forwarded'})
            self.assertEqual(result.stdout, '4\n')
            command = popen.call_args.args[0]
            self.assertEqual(command[0], 'docker')
            for flag in ('--network=none', '--read-only', '--cap-drop=ALL', '--pull=never', VERIFIER_IMAGE_ID):
                self.assertIn(flag, command)
            self.assertNotIn('SECRET=not-forwarded', command)
            self.assertEqual(popen.call_args.kwargs['env'], {'PATH': '/usr/bin:/bin'})
            self.assertEqual(self.verifier._docker_kill.call_count, 2)
        self.assertFalse(self.sandbox.roots)
        self.assertFalse(self.sandbox.binaries)

    def test_unowned_paths_and_budget_never_spawn(self):
        with patch('mutation_library.subprocess.Popen') as popen:
            with self.assertRaises(ValueError):
                self.sandbox.run(['/tmp/unowned/a.out', '0'], capture_output=True, timeout=5)
            self.sandbox.remaining = 0
            with self.assertRaises(OSError):
                self.sandbox.run(['/tmp/unowned/a.out', '0'], capture_output=True, timeout=5)
            popen.assert_not_called()

    def test_timeout_overflow_and_infrastructure_reject_and_cleanup(self):
        for captured, rc, exception in ((('', '', True, False), 0, subprocess.TimeoutExpired),
                                       (('', '', False, True), 0, OSError),
                                       (('', '', False, False), 125, OSError)):
            with self.subTest(rc=rc, captured=captured), self.sandbox.temporary_directory() as directory:
                root = Path(directory)
                (root/'mod.c').write_text('not executed')
                (root/'drv.c').write_text('not compiled')
                process = MagicMock(returncode=rc)
                process.__enter__.return_value = process
                self.verifier._communicate_capped.return_value = captured
                with patch('mutation_library.subprocess.Popen', return_value=process):
                    with self.assertRaises(exception):
                        self.sandbox.run(['gcc', *self.sandbox.FLAGS, str(root/'drv.c'), '-o', str(root/'a.out')],
                                         capture_output=True, timeout=10)
                self.verifier._docker_kill.assert_called_with('compile-owned', timeout=15)


# --------------------------------------------------------------------------- #
# Phase 1a — Taxonomy + registry boundaries (unchanged)                       #
# Native supervisor and fixture-contract regressions.
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from validation_supervisor import cleanup_containers


@unittest.skipUnless(sys.platform == 'linux', 'Linux subreaper/proc validation')
class ValidationSupervisorTests(unittest.TestCase):
    def run_case(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            driver = r'''
import json,os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from validation_supervisor import supervise
root=Path(sys.argv[2]); mode=sys.argv[3]
label='com.cmodels.strict-c.owner='+'a'*32
if mode=='timeout':
    # Child escapes the worker's process group; the supervisor must still reap it.
    detached="import os,time; from pathlib import Path; Path("+repr(str(root/'detached.pid'))+").write_text(str(os.getpid())); time.sleep(99)"
    worker="import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',"+repr(detached)+"],start_new_session=True); time.sleep(99)"
elif mode in ('signal','hangup'):
    worker='import os,signal,time; os.kill(os.getppid(),signal.'+('SIGHUP' if mode=='hangup' else 'SIGTERM')+'); time.sleep(99)'
else:
    worker='pass'
def cleanup(actual):
    assert actual==label
    (root/'cleanup').write_text(actual)
    return {'verified':mode!='cleanup-failure'}
result=supervise([sys.executable,'-c',worker],label,.7,root/'receipt.json',cleanup=cleanup)
assert (root/'cleanup').read_text()==label
assert result['process_cleanup_verified'],result
if mode=='timeout':
    assert result['status']=='timeout' and not result['passed'],result
    pid=int((root/'detached.pid').read_text())
    assert not Path('/proc',str(pid)).exists(),pid
elif mode in ('signal','hangup'):
    assert result['status']=='signal' and not result['passed'] and result['signals'],result
elif mode=='cleanup-failure':
    assert not result['passed'] and not result['cleanup']['verified'],result
else:
    assert result['passed'] and result['worker_returncode']==0,result
'''
            result = subprocess.run([sys.executable, '-I', '-B', '-c', driver,
                                     str(Path(__file__).resolve().parents[1]), directory, mode],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads((Path(directory)/'receipt.json').read_text())
            self.assertEqual(receipt['owner_label'], 'com.cmodels.strict-c.owner='+'a'*32)

    def test_deadline_reaps_detached_child(self):
        self.run_case('timeout')

    def test_signal_records_failure_and_cleans(self):
        self.run_case('signal')
        self.run_case('hangup')

    def test_success_requires_cleanup(self):
        self.run_case('success')
        self.run_case('cleanup-failure')

    def test_docker_cleanup_uses_exact_label_and_checks_absence(self):
        label = 'com.cmodels.strict-c.owner='+'b'*32
        with patch('validation_supervisor.subprocess.run', side_effect=[
            Mock(returncode=0, stdout='c'*12+'\n'), Mock(returncode=0, stdout=''),
            Mock(returncode=0, stdout='')]) as run:
            self.assertTrue(cleanup_containers(label)['verified'])
            self.assertEqual(run.call_args_list[0].args[0],
                             ['docker', 'ps', '-aq', '--filter', 'label='+label])
            self.assertEqual(run.call_args_list[1].args[0], ['docker', 'rm', '-f', 'c'*12])
            self.assertEqual(run.call_count, 3)

    def test_bad_container_list_never_removes(self):
        with patch('validation_supervisor.subprocess.run',
                   return_value=Mock(returncode=0, stdout='--all')) as run:
            self.assertFalse(cleanup_containers('com.cmodels.strict-c.owner='+'b'*32)['verified'])
            self.assertEqual(run.call_count, 1)

from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock


class MutationValidationHarnessTests(TestCase):
    def test_all_seven_fixture_contracts_without_execution(self):
        harness = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                    'validate_strict_c_mutation.py'))
        mutation = SimpleNamespace(
            _compile_and_run_many=Mock(side_effect=[[4, 6], [None], [None]]),
            _verify_sanitizer_evidence=Mock(side_effect=[
                (True, 'overflow-sanitizer-ok:witnesses=1'),
                (False, 'overflow-diagnostic-missing:input=2147483647_rc=0')]))
        engine = SimpleNamespace(admit_c_quad=Mock(side_effect=[
            {'admitted': True, 'verification': {'success': True}},
            {'admitted': False, 'verification': {'failure_kind': 'testbench_rejection'}}]))
        rows = []
        def record(name, run, accepts):
            outcome = run()
            self.assertTrue(accepts(outcome), name)
            rows.append(name)
        harness['run_cases'](mutation, engine, SimpleNamespace(verifier=object()), record)
        self.assertEqual(rows, ['parity', 'compile_failure', 'signed_overflow',
                               'missing_sanitizer', 'timeout', 'native_admission_valid',
                               'native_admission_wrong'])
        self.assertEqual(engine.admit_c_quad.call_count, 2)
        for call in engine.admit_c_quad.call_args_list:
            self.assertIs(call.kwargs['require_citation'], False)

# --------------------------------------------------------------------------- #
def test_iter2_taxonomy_has_exactly_six_modes():
    assert ITER_2_FAILURE_MODES == frozenset({
        "off_by_one", "type_unsafe_cast", "missing_bounds_check",
        "signed_overflow", "missing_input_validation", "wrong_arithmetic_op",
    })


def test_registry_covers_every_taxonomy_mode():
    for mode in ITER_2_FAILURE_MODES:
        assert mode in MUTATORS, f"taxonomy mode {mode!r} missing from registry"


def test_all_six_modes_implemented():
    implemented = {m for m in ITER_2_FAILURE_MODES if is_implemented(m)}
    assert implemented == {
        "off_by_one", "type_unsafe_cast", "missing_bounds_check",
        "wrong_arithmetic_op", "signed_overflow",
        "missing_input_validation"}


def test_unimplemented_mutator_raises_on_invocation():
    placeholder = mlib._UnimplementedMutator("future_mode")
    ctx = FamilyContext(oracle=lambda x: x, sample_inputs=(1, 2, 3))
    assert not placeholder.applicable_to(ctx)
    with pytest.raises(NotImplementedError, match="not.*yet implemented"):
        placeholder.mutate_oracle(ctx)


def test_unimplemented_mutator_mutate_code_also_raises():
    """Phase 1b parity: mutate_code on a placeholder must raise just like
    mutate_oracle. Two halves of the same 'declared but never injected' guard."""
    placeholder = mlib._UnimplementedMutator("future_mode")
    ctx = FamilyContext(original_code="int f(int x) { return x; }")
    with pytest.raises(NotImplementedError, match="not implemented"):
        placeholder.mutate_code(ctx, "int f(int x) { return x; }")


def test_oracle_code_parity_compiles_once_for_all_miss_inputs(monkeypatch):
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")
    real_run = mlib._MutationSandbox.run
    compile_calls = 0

    def counted_run(self, *args, **kwargs):
        nonlocal compile_calls
        command = args[0]
        if "-o" in command:
            compile_calls += 1
        return real_run(self, *args, **kwargs)

    monkeypatch.setattr(mlib._MutationSandbox, "run", counted_run)
    passed, reason = mlib._verify_oracle_code_parity(
        lambda value: value,
        lambda value: value + 100,
        "int f_0(int value) { return value; }",
        (1, 2, 3, 4, 5),
        "f_0",
    )

    assert passed is False
    assert reason.startswith("parity-mismatch")
    assert compile_calls == 1


def test_oracle_code_parity_runs_only_differentiating_inputs(monkeypatch):
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")
    real_run = mlib._MutationSandbox.run
    runtime_calls = 0

    def counted_run(self, *args, **kwargs):
        nonlocal runtime_calls
        command = args[0]
        if len(command) == 2 and command[0].endswith("a.out"):
            runtime_calls += 1
        return real_run(self, *args, **kwargs)

    monkeypatch.setattr(mlib._MutationSandbox, "run", counted_run)
    correct = lambda value: value
    wrong = lambda value: value + 1 if value == 3 else value

    assert mlib._verify_oracle_code_parity(
        correct,
        wrong,
        "int f_0(int value) { return value == 3 ? value + 1 : value; }",
        (0, 1, 2, 3, 4),
        "f_0",
        signature="int f_0(int value)",
    ) == (True, "parity-ok:input=3_out=4")
    assert runtime_calls == 1


def test_compile_runner_preserves_module_feature_test_macros():
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")
    source = (
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <stdlib.h>\n"
        "#include <unistd.h>\n"
        "int f_0(int value) {\n"
        "    char path[] = \"/tmp/c_models_test_XXXXXX\";\n"
        "    int fd = mkstemp(path);\n"
        "    if (fd < 0) return -1;\n"
        "    if (unlink(path) != 0) { (void)close(fd); return -1; }\n"
        "    if (close(fd) != 0) return -1;\n"
        "    return value;\n"
        "}\n"
    )

    assert mlib._compile_and_run_many(
        source, (7,), "f_0", gcc_bin=gcc_bin, expected_arity=1,
    ) == [7]


def test_compile_once_runner_preserves_multiarg_outputs():
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")

    assert mlib._compile_and_run_many(
        "int f_0(int a, int b, int c) { return a + b * c; }",
        ([1, 2, 3], (-4, 5, 6), (7, 0, -9)),
        "f_0",
        gcc_bin=gcc_bin,
    ) == [7, 26, 7]


def test_compile_once_runner_supports_structured_call_renderer():
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")

    def render(values, entry_fn):
        name = "values"
        literal = ", ".join(str(int(value)) for value in values)
        setup = f"        int {name}[] = {{{literal}}};\n"
        call = f"{entry_fn}({name}, sizeof {name} / sizeof {name}[0])"
        return setup, call

    assert mlib._compile_and_run_many(
        "#include <stddef.h>\n"
        "int f_0(const int *a, size_t n) {\n"
        "    int sum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) sum += a[i];\n"
        "    return sum;\n"
        "}\n",
        ((1, 2, 3), (-4, 5), (7,)),
        "f_0",
        gcc_bin=gcc_bin,
        expected_arity=2,
        case_renderer=render,
    ) == [6, 1, 7]


@pytest.mark.parametrize(
    "renderer",
    [
        lambda *_args: "not-a-pair",
        lambda *_args: ("", ""),
        lambda *_args: ("", object()),
        lambda *_args: (_ for _ in ()).throw(ValueError("bad fixture")),
    ],
)
def test_compile_once_runner_rejects_invalid_structured_renderer(renderer):
    assert mlib._compile_and_run_many(
        "int f_0(int value) { return value; }",
        ((1,),),
        "f_0",
        gcc_bin="gcc",
        case_renderer=renderer,
    ) == [None]


def test_structured_renderer_isolated_fallback_preserves_other_cases():
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")

    def render(values, entry_fn):
        if values[0] == 1:
            return "        this is invalid C;\n", f"{entry_fn}(0, 0)"
        literal = ", ".join(str(int(value)) for value in values)
        setup = f"        int values[] = {{{literal}}};\n"
        call = f"{entry_fn}(values, sizeof values / sizeof values[0])"
        return setup, call

    assert mlib._compile_and_run_many(
        "#include <stddef.h>\n"
        "int f_0(const int *a, size_t n) {\n"
        "    int sum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) sum += a[i];\n"
        "    return sum;\n"
        "}\n",
        ((1, 2), (3, 4)),
        "f_0",
        gcc_bin=gcc_bin,
        case_renderer=render,
    ) == [None, 7]


def test_compile_once_runner_preserves_long_outputs():
    """Parity transport must support repository families returning long."""
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")

    assert mlib._compile_and_run_many(
        "long f_0(long value) { return value + 3000000000L; }",
        (7,),
        "f_0",
        gcc_bin=gcc_bin,
        expected_arity=1,
    ) == [3000000007]


def test_compile_once_runner_isolates_malformed_input_conversion():
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")

    malformed = object()
    assert mlib._compile_and_run_many(
        "int f_0(int value) { return value; }",
        (malformed, 7),
        "f_0",
        gcc_bin=gcc_bin,
    ) == [None, 7]
    assert mlib._verify_oracle_code_parity(
        lambda value: 0,
        lambda value: 7 if value == 7 else 0,
        "int f_0(int value) { return value; }",
        (malformed, 7),
        "f_0",
    ) == (True, "parity-ok:input=7_out=7")


def test_compile_once_runner_filters_invalid_call_shape_before_gcc(monkeypatch):
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")

    real_run = mlib.subprocess.run
    compile_calls = 0

    def counted_run(*args, **kwargs):
        nonlocal compile_calls
        command = args[0]
        if "-o" in command:
            compile_calls += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(mlib.subprocess, "run", counted_run)
    source = "int f_0(int a, int b) { return a + b; }"
    inputs = (1, (3, 4))
    assert mlib._compile_and_run_many(
        source,
        inputs,
        "f_0",
        gcc_bin=gcc_bin,
        expected_arity=2,
    ) == [None, 7]
    assert compile_calls == 1
    assert mlib._verify_oracle_code_parity(
        lambda value: -1 if not isinstance(value, tuple) else 0,
        lambda value: sum(value) if isinstance(value, tuple) else -1,
        source,
        inputs,
        "f_0",
        signature="int f_0(int a, int b)",
    ) == (True, "parity-ok:input=(3, 4)_out=7")
    assert compile_calls == 2


@pytest.mark.parametrize(
    ("signature", "entry_fn", "expected"),
    [
        ("int f(void)", "f", 0),
        ("int f(int value)", "f", 1),
        ("int f(int a, int b, int c)", "f", 3),
        ("int f(int (*callback)(int, int), int value)", "f", 2),
        ("int f(int value, ...)", "f", None),
        ("int other(int value)", "f", None),
    ],
)
def test_signature_arity(signature, entry_fn, expected):
    assert mlib._signature_arity(signature, entry_fn) == expected


def test_oracle_code_parity_rejects_nondifferentiating_match():
    correct = lambda value: value
    wrong = lambda value: value if value == 0 else value + 1

    assert mlib._verify_admit_false_structural(correct, wrong, (0, 1))
    assert mlib._verify_oracle_code_parity(
        correct,
        wrong,
        "int f_0(int value) { return value; }",
        (0, 1),
        "f_0",
    ) == (
        False,
        "parity-mismatch:input=1_code=1_oracle=2",
    )


def test_oracle_code_parity_rejects_partial_sample_coherence():
    correct = lambda value: value
    wrong = lambda value: value + 1

    assert mlib._verify_oracle_code_parity(
        correct,
        wrong,
        "int f_0(int value) { return value == 0 ? value + 1 : value; }",
        (0, 1),
        "f_0",
    ) == (False, "parity-mismatch:input=1_code=1_oracle=2")


def test_oracle_code_parity_rejects_gnu_only_source():
    assert mlib._verify_oracle_code_parity(
        lambda value: value,
        lambda value: value + 1,
        "int f_0(int value) { return ({ value + 1; }); }",
        (1, 2),
        "f_0",
    ) == (False, "parity-mismatch:input=1_code=None_oracle=2")


def test_oracle_code_parity_rejects_signed_overflow_runtime():
    int_max = 2147483647
    assert mlib._verify_oracle_code_parity(
        lambda value: value,
        lambda value: -2147483648,
        "int f_0(int value) { return value + 1; }",
        (int_max,),
        "f_0",
    ) == (
        False,
        f"parity-mismatch:input={int_max}_code=None_oracle=-2147483648",
    )


def test_signed_overflow_evidence_requires_exact_ubsan_diagnostic():
    int_max = 2147483647
    assert mlib._verify_signed_overflow_evidence(
        "int f_0(int value) { return value + 1; }",
        (int_max,), "f_0", signature="int f_0(int value)",
    ) == (True, "signed-overflow-ubsan-ok:witnesses=1")
    passed, reason = mlib._verify_signed_overflow_evidence(
        "int f_0(int value) { return value; }",
        (int_max,), "f_0", signature="int f_0(int value)",
    )
    assert not passed
    assert reason.startswith("signed-overflow-diagnostic-missing")


def test_signed_overflow_evidence_rejects_partial_witness_coverage():
    passed, reason = mlib._verify_signed_overflow_evidence(
        "int f_0(int value) { return value + 1; }",
        (2147483647, 1), "f_0", signature="int f_0(int value)",
    )
    assert not passed
    assert reason.startswith("signed-overflow-diagnostic-missing:input=1")


def test_missing_bounds_evidence_requires_exact_asan_diagnostic():
    source = (
        "#include <stdlib.h>\n"
        "int f_0(int value) { volatile int *slots = malloc(sizeof *slots); "
        "if (slots == NULL) return -1; slots[0] = 0; slots[value] = 1; "
        "int out = slots[0]; free((void *)slots); return out; }")
    assert mlib._verify_missing_bounds_evidence(
        source, (1,), "f_0", signature="int f_0(int value)",
    ) == (True, "missing-bounds-check-sanitizer-ok:witnesses=1")
    passed, reason = mlib._verify_missing_bounds_evidence(
        source, (1, 0), "f_0", signature="int f_0(int value)",
    )
    assert not passed
    assert reason.startswith("missing-bounds-check-diagnostic-missing:input=0")


def test_missing_bounds_evidence_accepts_exact_ubsan_shift_diagnostic():
    source = (
        "#include <stdint.h>\n"
        "int f_0(int value) { volatile uint32_t word = UINT32_C(1); "
        "return (int)(word << value); }")
    assert mlib._verify_missing_bounds_evidence(
        source, (32,), "f_0", signature="int f_0(int value)",
    ) == (True, "missing-bounds-check-sanitizer-ok:witnesses=1")
    passed, reason = mlib._verify_missing_bounds_evidence(
        source, (32, 1), "f_0", signature="int f_0(int value)",
    )
    assert not passed
    assert reason.startswith(
        "missing-bounds-check-diagnostic-missing:input=1")


def test_missing_bounds_evidence_accepts_exact_ubsan_array_index_diagnostic():
    source = (
        "int f_0(int value) { static const int slots[2] = {3, 5}; "
        "return slots[value]; }")
    assert mlib._verify_missing_bounds_evidence(
        source, (-1,), "f_0", signature="int f_0(int value)",
    ) == (True, "missing-bounds-check-sanitizer-ok:witnesses=1")
    passed, reason = mlib._verify_missing_bounds_evidence(
        source, (-1, 0), "f_0", signature="int f_0(int value)",
    )
    assert not passed
    assert reason.startswith(
        "missing-bounds-check-diagnostic-missing:input=0")


def test_missing_bounds_evidence_rejects_unrelated_ubsan_diagnostic():
    passed, reason = mlib._verify_missing_bounds_evidence(
        "int f_0(int value) { return value + 1; }",
        (2147483647,), "f_0", signature="int f_0(int value)",
    )
    assert not passed
    assert reason.startswith("missing-bounds-check-diagnostic-missing")


# --------------------------------------------------------------------------- #
# Phase 1a + 1b — Concrete mutator shapes (oracle + code)                     #
# --------------------------------------------------------------------------- #
def test_offbyone_mutator_oracle_shifts_by_plus_one():
    correct = lambda x: x * 3 + 7
    ctx = FamilyContext(oracle=correct, sample_inputs=(0, 1, 2, 5, 10))
    wrong = OffByOneMutator().mutate_oracle(ctx)
    for inp in ctx.sample_inputs:
        assert wrong(inp) == correct(inp) + 1


def test_offbyone_mutator_code_applies_plus_one_to_entry_returns_only():
    """Phase 1b entry-function-scope per lead's T17:30Z concession (superseding
    the T16:30Z 'apply to ALL' framing — empirical refutation by exercise on
    family_clamp showed helper +1 propagates non-uniformly through entry
    arithmetic, causing check-(2) to LOUD-skip ALL negatives).

    Entry-scoping ensures: ENTRY function's returns get +1; HELPER functions'
    returns stay UNCHANGED → entry's output is off by exactly +1, matching
    mutated_oracle → check-(2) passes."""
    src = (
        "static int helper_0(int x) {\n"
        "    if (x < 0) return -1;\n"          # helper return — must stay UNCHANGED
        "    return x * 2;\n"                  # helper return — must stay UNCHANGED
        "}\n"
        "int f_0(int seed) {\n"
        "    if (seed < 0) return helper_0(seed);\n"  # entry early return — gets +1
        "    int x = helper_0(seed);\n"
        "    return x;\n"                      # entry main return — gets +1
        "}\n"
    )
    mutated = OffByOneMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )
    # Helper returns UNCHANGED (no +1 added)
    assert "return -1;" in mutated, "helper's `return -1;` must stay unchanged"
    assert "return x * 2;" in mutated, "helper's `return x * 2;` must stay unchanged"
    # Entry returns get +1
    assert "return (helper_0(seed)) + 1;" in mutated, "entry early return gets +1"
    assert "return (x) + 1;" in mutated, "entry main return gets +1"


def test_offbyone_mutator_code_falls_back_to_all_returns_when_entry_fn_unset():
    """Backward-compat: without ctx.entry_fn, falls back to file-wide all-
    returns mutation (Phase-1a behavior). check-(2) will LOUD-skip the
    result if it produces non-uniform output (the empirical case)."""
    src = (
        "int f_0(int seed) {\n"
        "    if (seed < 0) return -1;\n"
        "    int x = seed * 2;\n"
        "    return x;\n"
        "}\n"
    )
    mutated = OffByOneMutator().mutate_code(FamilyContext(), src)  # no entry_fn
    assert "return (-1) + 1;" in mutated
    assert "return (x) + 1;" in mutated
    assert mutated.count("return (") == 2


def test_offbyone_mutator_code_helperless_family_still_correct_with_entry_scope():
    """Entry-scoping shouldn't break the simple helper-less family case lead's
    T16:30Z framing handled — entry function's returns get +1, no helpers
    to confuse."""
    src = (
        "int f_0(int seed) {\n"
        "    if (seed < 0) return -1;\n"
        "    return seed + 5;\n"
        "}\n"
    )
    mutated = OffByOneMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )
    assert "return (-1) + 1;" in mutated
    assert "return (seed + 5) + 1;" in mutated


def test_entry_scope_ignores_braces_in_comments_and_literals():
    """Lexical braces must not truncate entry-function mutation scope."""
    src = (
        "int f_0(int x) {\n"
        "    const char *text = \"}\";\n"
        "    char brace = '}';\n"
        "    /* } */\n"
        "    // }\n"
        "    (void)text; (void)brace;\n"
        "    return x + 5;\n"
        "}\n"
        "static int helper_0(int x) { return x; }\n"
    )

    mutated = OffByOneMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )

    assert "return (x + 5) + 1;" in mutated
    assert "helper_0(int x) { return x; }" in mutated


def test_entry_scope_ignores_function_signatures_in_comments():
    """Comment text cannot impersonate the entry-function definition."""
    src = (
        "/* int f_0(int x) { return x + 100; } */\n"
        "static int helper_0(int x) { return x; }\n"
        "int f_0(int x) { return x + 5; }\n"
    )

    mutated = OffByOneMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )

    assert "/* int f_0(int x) { return x + 100; } */" in mutated
    assert "helper_0(int x) { return x; }" in mutated
    assert "int f_0(int x) { return (x + 5) + 1; }" in mutated


def test_offbyone_ignores_return_text_in_entry_comments_and_literals():
    """Only executable return statements are mutation sites."""
    src = (
        "int f_0(int x) {\n"
        "    const char *text = \"return x + 100;\";\n"
        "    /* return x + 200; */\n"
        "    (void)text;\n"
        "    return x + 5;\n"
        "}\n"
    )

    mutated = OffByOneMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )

    assert '"return x + 100;"' in mutated
    assert "/* return x + 200; */" in mutated
    assert "return (x + 5) + 1;" in mutated


def test_wrongarithmeticop_mutator_oracle_doubles():
    correct = lambda x: x + 5
    ctx = FamilyContext(oracle=correct, sample_inputs=(0, 1, 2, 5, 10))
    wrong = WrongArithmeticOpMutator().mutate_oracle(ctx)
    for inp in ctx.sample_inputs:
        assert wrong(inp) == correct(inp) * 2


def test_scale_entry_return_expressions_is_scoped_and_lexically_safe():
    src = (
        "static int helper_0(int x) { return x + 100; }\n"
        "int f_0(int seed) {\n"
        "    const char *text = \"return seed;\";\n"
        "    /* return seed + 2; */\n"
        "    if (seed < 0) return -1;\n"
        "    return seed + 5;\n"
        "}\n"
    )
    mutated = scale_entry_return_expressions(src, "f_0")
    assert "return x + 100;" in mutated
    assert '"return seed;"' in mutated
    assert "/* return seed + 2; */" in mutated
    assert "return (-1) * 2;" in mutated
    assert "return (seed + 5) * 2;" in mutated


def test_type_unsafe_cast_mutator_narrows_oracle_modulo_256():
    ctx = FamilyContext(
        entry_fn="f_0", oracle=lambda value: value,
        sample_inputs=(-1, 0, 255, 256, 7862),
    )
    mutator = TypeUnsafeCastMutator()
    assert mutator.applicable_to(ctx)
    assert [mutator.mutate_oracle(ctx)(value) for value in ctx.sample_inputs] == (
        [255, 0, 255, 0, 182])


def test_narrow_entry_return_expressions_is_scoped_and_lexically_safe():
    src = (
        "static int helper_0(int x) { return x + 1000; }\n"
        "int f_0(int seed) {\n"
        "    const char *text = \"return seed;\";\n"
        "    /* return seed + 2; */\n"
        "    if (seed < 0) return -1;\n"
        "    return helper_0(seed);\n"
        "}\n"
    )
    mutated = narrow_entry_return_expressions(src, "f_0")
    assert "return x + 1000;" in mutated
    assert '"return seed;"' in mutated
    assert "/* return seed + 2; */" in mutated
    assert "return (int)(unsigned char)(-1);" in mutated
    assert "return (int)(unsigned char)(helper_0(seed));" in mutated


def test_remove_floor_mod_input_normalization_is_exact_one():
    source = "int f(int seed) { return (((seed % 17) + 17) % 17); }"
    assert remove_floor_mod_input_normalization(source, "seed", 17) == (
        "int f(int seed) { return (seed % 17); }")
    with pytest.raises(ValueError, match="exactly one"):
        remove_floor_mod_input_normalization(source + source, "seed", 17)


def test_missing_input_validation_requires_paired_family_hooks():
    mutator = MissingInputValidationMutator()
    incomplete = FamilyContext(
        oracle_mutation_hooks={"missing_input_validation": lambda value: value})
    assert not mutator.applicable_to(incomplete)
    complete = FamilyContext(
        oracle_mutation_hooks={"missing_input_validation": lambda value: value},
        code_mutation_hooks={"missing_input_validation": lambda code: code},
    )
    assert mutator.applicable_to(complete)
    assert mutator.mutate_oracle(complete)(4) == 4
    assert mutator.mutate_code(complete, "code") == "code"


def test_missing_bounds_check_requires_paired_family_hooks():
    mutator = MissingBoundsCheckMutator()
    incomplete = FamilyContext(
        oracle_mutation_hooks={"missing_bounds_check": lambda value: value})
    assert not mutator.applicable_to(incomplete)
    complete = FamilyContext(
        oracle_mutation_hooks={"missing_bounds_check": lambda value: value},
        code_mutation_hooks={"missing_bounds_check": lambda code: code},
    )
    assert mutator.applicable_to(complete)
    assert mutator.mutate_oracle(complete)(7) == 7
    assert mutator.mutate_code(complete, "code") == "code"


def test_signed_overflow_requires_paired_family_hooks():
    mutator = SignedOverflowMutator()
    incomplete = FamilyContext(
        oracle_mutation_hooks={"signed_overflow": lambda value: value})
    assert not mutator.applicable_to(incomplete)
    complete = FamilyContext(
        oracle_mutation_hooks={"signed_overflow": lambda value: value},
        code_mutation_hooks={"signed_overflow": lambda code: code},
    )
    assert mutator.applicable_to(complete)
    assert mutator.verification_kind == "signed_overflow_sanitizer"


def test_wrongarithmeticop_mutator_code_swaps_first_plus_in_entry_function():
    """Phase 1b: with entry_fn, swap is scoped to entry body only (same shape
    as OffByOne entry-scoping; lead's T17:30Z concession point 2)."""
    src = (
        "static int helper_0(int x) { return x + 100; }\n"  # helper `+` UNCHANGED
        "int f_0(int seed) { return seed + 5; }\n"          # entry `+` → `*`
    )
    mutated = WrongArithmeticOpMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )
    assert "return x + 100;" in mutated, "helper's `+` must stay unchanged"
    assert "return seed * 5;" in mutated, "entry's first `+` becomes `*`"


def test_wrongarithmeticop_ignores_operators_in_comments_and_literals():
    """Only executable arithmetic operators are mutation sites."""
    src = (
        "int f_0(int x) {\n"
        "    const char *text = \" + \";\n"
        "    /* + */\n"
        "    (void)text;\n"
        "    return x + 5;\n"
        "}\n"
    )

    mutated = WrongArithmeticOpMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )

    assert '" + "' in mutated
    assert "/* + */" in mutated
    assert "return x * 5;" in mutated


def test_wrongarithmeticop_mutator_code_falls_back_to_file_wide_when_entry_fn_unset():
    """Backward-compat: without entry_fn, file-wide first-op swap (Phase-1a
    shape)."""
    src = "int f(int x) { return x + 5; }"
    mutated = WrongArithmeticOpMutator().mutate_code(FamilyContext(), src)
    assert mutated == "int f(int x) { return x * 5; }"


def test_wrongarithmeticop_mutator_code_falls_back_to_times_to_plus_in_entry():
    src = "int f_0(int x) { return x * 5; }"
    mutated = WrongArithmeticOpMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )
    assert "return x + 5;" in mutated


def test_wrongarithmeticop_mutator_code_passthrough_when_no_op_found():
    """No arithmetic operator → return unchanged; check-(2) LOUD-skips
    the negative as non-breaking."""
    src = "int f_0(int x) { return x; }"
    mutated = WrongArithmeticOpMutator().mutate_code(
        FamilyContext(entry_fn="f_0"), src,
    )
    assert mutated == src


def test_mutators_applicable_only_when_oracle_provided():
    no_oracle = FamilyContext(oracle=None, sample_inputs=(1, 2))
    assert not OffByOneMutator().applicable_to(no_oracle)
    assert not WrongArithmeticOpMutator().applicable_to(no_oracle)


# --------------------------------------------------------------------------- #
# Phase 1b — env-detection helpers                                            #
# --------------------------------------------------------------------------- #
def test_gcc_available_returns_bool():
    assert isinstance(gcc_available(), bool)


def test_gcc_resolver_uses_strict_engine_activation(monkeypatch):
    """A cached English src engine must not masquerade as absent GCC."""
    from types import SimpleNamespace

    calls = []

    def activate():
        calls.append("strict")
        return SimpleNamespace(_resolve_gcc=lambda: "gcc-test-strict")

    monkeypatch.setattr(mlib, "_activate_strict_engine", activate)
    assert mlib._resolved_gcc() == "gcc"
    assert calls == ["strict"]


def test_gcc_resolver_preserves_unavailable_result(monkeypatch):
    from types import SimpleNamespace

    def unavailable():
        raise ImportError("strict-C engine unavailable")
    monkeypatch.setattr(mlib, "_activate_strict_engine", unavailable)
    assert mlib.gcc_available() is False


def test_gcc_resolver_ignores_cached_english_src():
    from src_root_loader import activate_src_root

    activate_src_root("english_meaning_pipeline")
    try:
        import src.verification.engine as english_engine

        assert "english_meaning_pipeline" in english_engine.__file__
        result = mlib._resolved_gcc()
        strict_engine = sys.modules["src.verification.engine"]
        assert "strict_c_pipeline" in strict_engine.__file__
        assert result == "gcc"
    finally:
        activate_src_root("strict_c_pipeline")


def test_admit_c_quad_available_returns_bool():
    from mutation_library import admit_c_quad_available
    assert isinstance(admit_c_quad_available(), bool)


def test_admit_c_quad_available_ignores_cached_english_src():
    """A prior English import cannot hide the installed strict-C admit gate."""
    gem_root = os.path.join(os.path.dirname(_SCRIPTS), "gem_pipeline")
    if gem_root not in sys.path:
        sys.path.insert(0, gem_root)
    from src_root_loader import activate_src_root

    activate_src_root("english_meaning_pipeline")
    try:
        import src.verification.engine as english_engine

        assert "english_meaning_pipeline" in english_engine.__file__
        assert mlib.admit_c_quad_available() is True
        strict_engine = sys.modules["src.verification.engine"]
        assert "strict_c_pipeline" in strict_engine.__file__
        assert hasattr(strict_engine, "admit_c_quad")
    finally:
        activate_src_root("strict_c_pipeline")


# --------------------------------------------------------------------------- #
# Phase 1b — GenTelemetry LOUD-counted emit/skip                              #
# --------------------------------------------------------------------------- #
def test_telemetry_counts_emits_and_skips():
    t = GenTelemetry()
    t.emit("off_by_one")
    t.emit("off_by_one")
    t.skip("type_unsafe_cast", "unimplemented-placeholder")
    t.skip("type_unsafe_cast", "unimplemented-placeholder")
    t.skip("off_by_one", "check-2-parity:env-absent:gcc")
    assert t.emitted_by_mode["off_by_one"] == 2
    assert t.skipped_by_mode_and_reason[("type_unsafe_cast", "unimplemented-placeholder")] == 2
    assert t.skipped_by_mode_and_reason[("off_by_one", "check-2-parity:env-absent:gcc")] == 1


def test_telemetry_summary_lists_nonzero_counts():
    t = GenTelemetry()
    t.emit("off_by_one")
    t.skip("type_unsafe_cast", "unimplemented-placeholder")
    summary = t.summary()
    assert "off_by_one: 1" in summary
    assert "type_unsafe_cast | unimplemented-placeholder: 1" in summary
    assert "LOUD, never silent" in summary


# --------------------------------------------------------------------------- #
# Phase 1b — gen_via_mutation_lib gates (check-1/2/3 enforcement)             #
# --------------------------------------------------------------------------- #
def test_gen_via_mutation_lib_louds_skips_when_original_code_absent():
    """No original_code → mutate_code can't run → LOUD-skip with reason
    'ctx.original_code-required-for-mutate_code'. Never silent."""
    ctx = FamilyContext(oracle=lambda x: x + 5, sample_inputs=(1, 2, 3))
    telemetry = GenTelemetry()
    entries = gen_via_mutation_lib(
        ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2, 3),
        telemetry=telemetry,
    )
    assert entries == []
    assert telemetry.skipped_by_mode_and_reason[
        ("off_by_one", "ctx.original_code-required-for-mutate_code")
    ] == 1


def test_gen_via_mutation_lib_louds_skips_when_positive_quad_absent(monkeypatch):
    """With original_code but no positive_quad → check-(3) can't build
    mutated_quad → LOUD-skip with reason 'ctx.positive_quad-required'."""
    # Force check-(2) to pass so we reach check-(3)'s missing-quad branch
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    ctx = FamilyContext(
        oracle=lambda x: x + 5, sample_inputs=(1, 2, 3),
        original_code="int f(int x) { return x + 5; }",
        entry_fn="f",
    )
    telemetry = GenTelemetry()
    entries = gen_via_mutation_lib(
        ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2, 3),
        telemetry=telemetry,
    )
    assert entries == []
    assert telemetry.skipped_by_mode_and_reason[
        ("off_by_one", "ctx.positive_quad-required-for-check-3")
    ] == 1


def test_gen_via_mutation_lib_rejects_unbound_positive_quad_before_gates(
    monkeypatch,
):
    """Check-(3) must reject the mutation of the exact source from check-(2)."""
    oracle_calls = 0

    def correct(value):
        nonlocal oracle_calls
        oracle_calls += 1
        return value + 5

    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("unbound quad reached parity gate"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: pytest.fail("unbound quad reached admission gate"),
    )
    original = "int f(int x) { return x + 5; }"
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=correct,
        sample_inputs=(1,),
        original_code=original,
        entry_fn="f",
        positive_quad={
            "code": "int f(int x) { return 0; }",
            "testbench": "",
            "instruction": "",
            "reasoning": "",
            "topic": "",
        },
    )

    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "positive-quad-code-mismatch"): 1,
    }
    assert oracle_calls == 0


def test_gen_via_mutation_lib_snapshots_positive_quad_before_gates(monkeypatch):
    """A faulty Mapping cannot abort generation after expensive parity work."""
    class BrokenQuad(Mapping):
        def __getitem__(self, key):
            if key == "code":
                return "int f(int x) { return x; }"
            raise KeyError(key)

        def __iter__(self):
            raise RuntimeError("cannot snapshot quad")

        def __len__(self):
            return 1

    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("faulty quad reached parity gate"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda x: x,
        sample_inputs=(1,),
        original_code="int f(int x) { return x; }",
        entry_fn="f",
        positive_quad=BrokenQuad(),
    )

    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "positive-quad-snapshot-error:RuntimeError"): 1,
    }


def test_gen_via_mutation_lib_reuses_one_positive_quad_snapshot_per_call(
    monkeypatch,
):
    """Two applicable modes must share one immutable positive metadata view."""
    class CountingQuad(Mapping):
        def __init__(self, payload):
            self.payload = payload
            self.iterations = 0

        def __getitem__(self, key):
            return self.payload[key]

        def __iter__(self):
            self.iterations += 1
            return iter(self.payload)

        def __len__(self):
            return len(self.payload)

    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    admitted_quads = []
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda quad: admitted_quads.append(quad) or (True, "mocked-rejected"),
    )
    original = "int f(int x) { return x + 1; }"
    positive_quad = CountingQuad({
        "code": original,
        "testbench": "bound-testbench",
        "instruction": "",
        "reasoning": "",
        "topic": "",
    })
    ctx = FamilyContext(
        oracle=lambda x: x + 1,
        sample_inputs=(1,),
        original_code=original,
        entry_fn="f",
        positive_quad=positive_quad,
    )

    entries = gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=(1,),
    )
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op",
    }
    assert positive_quad.iterations == 1
    assert [quad["testbench"] for quad in admitted_quads] == [
        "bound-testbench", "bound-testbench",
    ]


def test_gen_via_mutation_lib_louds_skips_when_check2_fails(monkeypatch):
    """Mock check-(2) to fail → LOUD-skip with check-2-parity reason."""
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (False, "no-parity-input-found"))
    ctx = FamilyContext(
        oracle=lambda x: x + 5, sample_inputs=(1, 2, 3),
        original_code="int f(int x) { return x + 5; }",
        entry_fn="f",
        positive_quad={"code": "int f(int x) { return x + 5; }", "testbench": "", "instruction": "", "reasoning": "", "topic": ""},
    )
    telemetry = GenTelemetry()
    entries = gen_via_mutation_lib(
        ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2, 3),
        telemetry=telemetry,
    )
    assert entries == []
    skip_keys = [k for k in telemetry.skipped_by_mode_and_reason if k[0] == "off_by_one"]
    assert any("check-2-parity" in k[1] for k in skip_keys)


def test_gen_via_mutation_lib_require_admit_c_quad_raises_on_env_absent(monkeypatch):
    """Production-bound callers set require_admit_c_quad=True; env-absent must
    RAISE rather than LOUD-skip (a production fan-out cannot proceed with
    structural-only negatives flowing to training)."""
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (False, "env-absent:admit_c_quad"))
    ctx = FamilyContext(
        oracle=lambda x: x + 5, sample_inputs=(1, 2, 3),
        original_code="int f(int x) { return x + 5; }",
        entry_fn="f",
        positive_quad={"code": "int f(int x) { return x + 5; }", "testbench": "", "instruction": "", "reasoning": "", "topic": ""},
    )
    with pytest.raises(RuntimeError, match="require_admit_c_quad=True"):
        gen_via_mutation_lib(
            ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2, 3),
            require_admit_c_quad=True,
        )


def test_gen_via_mutation_lib_loud_skips_unimplemented_modes(monkeypatch):
    """Lead's Q1 refinement: silent skip of placeholder-mode declarations
    would hide family misconfig. Telemetry must count these."""
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    ctx = FamilyContext(
        oracle=lambda x: x + 1, sample_inputs=(1, 2, 3),
        original_code="int f(int x) { return x + 1; }",
        entry_fn="f",
        positive_quad={"code": "int f(int x) { return x + 1; }", "testbench": "", "instruction": "", "reasoning": "", "topic": ""},
    )
    telemetry = GenTelemetry()
    original = mlib.MUTATORS["signed_overflow"]
    monkeypatch.setitem(
        mlib.MUTATORS, "signed_overflow",
        mlib._UnimplementedMutator("signed_overflow"))
    entries = gen_via_mutation_lib(
        ctx=ctx, applicable_modes=["off_by_one", "signed_overflow"],
        test_inputs=(1, 2, 3), telemetry=telemetry)
    assert original is not mlib.MUTATORS["signed_overflow"]
    # off_by_one should emit (mocked gates pass); others should LOUD-skip
    assert all(e["spec_failure_mode"] == "off_by_one" for e in entries)
    assert telemetry.skipped_by_mode_and_reason[("signed_overflow", "unimplemented-placeholder")] == 1


def test_gen_via_mutation_lib_emits_with_code_field_when_all_gates_pass(monkeypatch):
    """End-to-end: mocked check-(2)+check-(3) pass → negatives emit with
    polarity=negative, spec_failure_mode set, code field populated, and
    verified_admitted=False (stamped by gen_via_mutation_lib after passing
    check-(3))."""
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    correct = lambda x: x + 5
    ctx = FamilyContext(
        oracle=correct, sample_inputs=(1, 2, 3),
        original_code="int f(int x) { return x + 5; }",
        entry_fn="f",
        positive_quad={"code": "int f(int x) { return x + 5; }", "testbench": "", "instruction": "", "reasoning": "", "topic": ""},
    )
    entries = gen_via_mutation_lib(
        ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2, 3),
    )
    assert len(entries) == 3  # all 3 inputs differentiate under +1 mutation
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["spec_failure_mode"] == "off_by_one"
        assert e["code"] is not None and "return (x + 5) + 1;" in e["code"]
        assert e["verified_admitted"] is False
        assert e["expected"] == correct(e["input"]) + 1


def test_gen_via_mutation_lib_evaluates_builtin_oracle_once_per_input(
    monkeypatch,
):
    """Built-in output transforms must reuse each correct-oracle result."""
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    calls = 0

    def correct(value):
        nonlocal calls
        calls += 1
        return value + 5

    original = "int f(int x) { return x + 5; }"
    entries = gen_via_mutation_lib(
        ctx=FamilyContext(
            oracle=correct,
            sample_inputs=(1, 2, 3),
            original_code=original,
            entry_fn="f",
            positive_quad={
                "code": original,
                "testbench": "",
                "instruction": "",
                "reasoning": "",
                "topic": "",
            },
        ),
        applicable_modes=["off_by_one"],
        test_inputs=(1, 2, 3),
    )

    assert [entry["expected"] for entry in entries] == [7, 8, 9]
    assert calls == 3


def test_gen_via_mutation_lib_reuses_correct_outputs_across_builtin_modes(
    monkeypatch,
):
    """Built-in modes share one correct-oracle snapshot for the whole call."""
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    calls = 0

    def correct(value):
        nonlocal calls
        calls += 1
        return value + 5

    original = "int f(int x) { return x + 5; }"
    entries = gen_via_mutation_lib(
        ctx=FamilyContext(
            oracle=correct,
            sample_inputs=(1, 2, 3),
            original_code=original,
            entry_fn="f",
            positive_quad={
                "code": original,
                "testbench": "",
                "instruction": "",
                "reasoning": "",
                "topic": "",
            },
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=(1, 2, 3),
    )

    expected_by_mode = {
        "off_by_one": [7, 8, 9],
        "wrong_arithmetic_op": [12, 14, 16],
    }
    for mode, expected in expected_by_mode.items():
        assert [
            entry["expected"]
            for entry in entries
            if entry["spec_failure_mode"] == mode
        ] == expected
    assert calls == 3


def test_gen_via_mutation_lib_isolates_mutate_output_lookup_error(monkeypatch):
    """A faulty optional fast-path property cannot suppress later modes."""
    class BrokenOutputLookupMutator:
        failure_mode = "off_by_one"

        def applicable_to(self, ctx):
            return True

        def mutate_oracle(self, ctx):
            return lambda value: ctx.oracle(value) + 1

        @property
        def mutate_output(self):
            raise LookupError("broken optional output transform")

        def mutate_code(self, ctx, original_code):
            return original_code.replace("+ 5", "+ 6")

    monkeypatch.setitem(
        mlib.MUTATORS, "off_by_one", BrokenOutputLookupMutator(),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    original = "int f(int x) { return x + 5; }"
    telemetry = GenTelemetry()
    entries = gen_via_mutation_lib(
        ctx=FamilyContext(
            oracle=lambda value: value + 5,
            sample_inputs=(1,),
            original_code=original,
            entry_fn="f",
            positive_quad={
                "code": original,
                "testbench": "",
                "instruction": "",
                "reasoning": "",
                "topic": "",
            },
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=(1,),
        telemetry=telemetry,
    )

    assert [entry["spec_failure_mode"] for entry in entries] == [
        "wrong_arithmetic_op",
    ]
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "mutate-output-lookup-error:LookupError"): 1,
    }


def test_gen_via_mutation_lib_does_not_build_unused_output_oracle(monkeypatch):
    """Output transforms must not construct the redundant wrapped oracle."""
    class OutputTransformMutator:
        failure_mode = "off_by_one"

        def applicable_to(self, ctx):
            return True

        def mutate_oracle(self, ctx):
            raise AssertionError("unused wrapped oracle constructed")

        def mutate_output(self, value, correct_output):
            return correct_output + 1

        def mutate_code(self, ctx, original_code):
            return original_code.replace("+ 5", "+ 6")

    monkeypatch.setitem(
        mlib.MUTATORS, "off_by_one", OutputTransformMutator(),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    original = "int f(int x) { return x + 5; }"
    entries = gen_via_mutation_lib(
        ctx=FamilyContext(
            oracle=lambda value: value + 5,
            sample_inputs=(1,),
            original_code=original,
            entry_fn="f",
            positive_quad={
                "code": original,
                "testbench": "",
                "instruction": "",
                "reasoning": "",
                "topic": "",
            },
        ),
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
    )

    assert [entry["expected"] for entry in entries] == [7]


def test_gen_via_mutation_lib_binds_one_oracle_snapshot_through_emission(
    monkeypatch,
):
    """A drifting oracle cannot change labels after code parity passes."""
    if mlib._resolved_gcc() is None:
        pytest.skip("gcc not available")

    class DriftingMutator:
        failure_mode = "off_by_one"

        def __init__(self):
            self.calls = 0

        def applicable_to(self, ctx):
            return True

        def mutate_oracle(self, ctx):
            values = iter((1, 1, 2))

            def wrong(_):
                self.calls += 1
                return next(values)

            return wrong

        def mutate_code(self, ctx, original_code):
            return "int f_0(int value) { (void)value; return 1; }"

    mutator = DriftingMutator()
    monkeypatch.setitem(mlib.MUTATORS, "off_by_one", mutator)
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    ctx = FamilyContext(
        signature="int f_0(int value)",
        entry_fn="f_0",
        oracle=lambda _: 0,
        sample_inputs=(7,),
        original_code="int f_0(int value) { (void)value; return 0; }",
        positive_quad={
            "code": "int f_0(int value) { (void)value; return 0; }",
            "testbench": "",
            "instruction": "",
            "reasoning": "",
            "topic": "",
        },
    )

    entries = gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(7,),
    )
    assert [entry["expected"] for entry in entries] == [1]
    assert mutator.calls == 1


def test_gen_via_mutation_lib_binds_distinct_emitted_inputs(monkeypatch):
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda value: value,
        sample_inputs=(0,),
        original_code="int f_0(int value) { return value; }",
        entry_fn="f_0",
        positive_quad={
            "code": "int f_0(int value) { return value; }",
            "testbench": "",
            "instruction": "",
            "reasoning": "",
            "topic": "",
        },
        code_mutation_hooks={
            "off_by_one": lambda _: (
                "int f_0(int value) { "
                "return value == 0 ? value + 1 : value; }"
            ),
        },
    )

    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "check-2-parity:parity-mismatch:input=1_code=1_oracle=2"): 1,
    }


def test_gen_via_mutation_lib_counts_no_differentiating_test_input(monkeypatch):
    class SampleOnlyMutator:
        failure_mode = "off_by_one"

        def applicable_to(self, ctx):
            return True

        def mutate_oracle(self, ctx):
            return lambda value: 1 if value == 0 else 0

        def mutate_code(self, ctx, original_code):
            return "int f_0(int value) { return value == 0 ? 1 : 0; }"

    monkeypatch.setitem(mlib.MUTATORS, "off_by_one", SampleOnlyMutator())
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda _: 0,
        sample_inputs=(0,),
        original_code="int f_0(int value) { (void)value; return 0; }",
        positive_quad={
            "code": "int f_0(int value) { (void)value; return 0; }",
            "testbench": "",
            "instruction": "",
            "reasoning": "",
            "topic": "",
        },
    )

    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "no-differentiating-test-input"): 1,
    }


def test_gen_via_mutation_lib_code_mutation_hooks_override(monkeypatch):
    """FamilyContext.code_mutation_hooks lets a family override the shared
    mutator's mutate_code for sophisticated transforms. Hook takes precedence."""
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    custom_transform = lambda src: "CUSTOM_TRANSFORM_APPLIED"
    ctx = FamilyContext(
        oracle=lambda x: x + 5, sample_inputs=(1, 2, 3),
        original_code="int f(int x) { return x + 5; }",
        entry_fn="f",
        positive_quad={"code": "int f(int x) { return x + 5; }", "testbench": "", "instruction": "", "reasoning": "", "topic": ""},
        code_mutation_hooks={"off_by_one": custom_transform},
    )
    entries = gen_via_mutation_lib(
        ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2, 3),
    )
    assert all(e["code"] == "CUSTOM_TRANSFORM_APPLIED" for e in entries)


@pytest.mark.parametrize("invalid_code", [None, "", "   \n"])
def test_gen_via_mutation_lib_skips_invalid_mutated_code_before_gates(
    monkeypatch, invalid_code,
):
    """Broken family hooks fail closed instead of crashing in compilation."""
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("invalid code reached parity gate"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda x: x,
        sample_inputs=(1,),
        original_code="int f(int x) { return x; }",
        entry_fn="f",
        positive_quad={"code": "int f(int x) { return x; }"},
        code_mutation_hooks={"off_by_one": lambda _: invalid_code},
    )

    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "mutate-code-invalid"): 1,
    }


def test_gen_via_mutation_lib_skips_unchanged_code_before_gates(monkeypatch):
    """A mutation must change source; no-op hooks avoid expensive gates."""
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("unchanged code reached parity gate"),
    )
    original = "int f(int x) { return x; }"
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda x: x,
        sample_inputs=(1,),
        original_code=original,
        entry_fn="f",
        positive_quad={"code": original},
        code_mutation_hooks={"off_by_one": lambda _: original},
    )

    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "mutate-code-no-change"): 1,
    }


def test_gen_via_mutation_lib_isolates_oracle_evaluation_error(monkeypatch):
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("broken oracle reached parity"),
    )

    def broken_oracle(value):
        if value == 2:
            raise RuntimeError("family fixture failed")
        return value

    telemetry = GenTelemetry()
    ctx = FamilyContext(oracle=broken_oracle, sample_inputs=(1, 2))
    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1, 2),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "oracle-evaluation-error:RuntimeError"): 1,
    }


def test_gen_via_mutation_lib_isolates_mutate_oracle_error(monkeypatch):
    class BrokenOracleMutator:
        failure_mode = "off_by_one"

        def applicable_to(self, ctx):
            return True

        def mutate_oracle(self, ctx):
            raise ArithmeticError("cannot build oracle")

        def mutate_code(self, ctx, original_code):
            return original_code

    monkeypatch.setitem(
        mlib.MUTATORS, "off_by_one", BrokenOracleMutator(),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(oracle=lambda value: value, sample_inputs=(1,))
    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "mutate-oracle-error:ArithmeticError"): 1,
    }


def test_gen_via_mutation_lib_isolates_mutation_hook_error(monkeypatch):
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("broken hook reached parity"),
    )

    def broken_hook(_):
        raise LookupError("missing mutation site")

    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda value: value,
        sample_inputs=(1,),
        original_code="int f(int value) { return value; }",
        positive_quad={"code": "int f(int value) { return value; }"},
        code_mutation_hooks={"off_by_one": broken_hook},
    )
    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "mutate-code-error:LookupError"): 1,
    }


def test_gen_via_mutation_lib_skips_duplicate_mode_once(monkeypatch):
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda value: value,
        sample_inputs=(1,),
        original_code="int f(int value) { return value; }",
        positive_quad={
            "code": "int f(int value) { return value; }",
            "testbench": "",
            "instruction": "",
            "reasoning": "",
            "topic": "",
        },
    )

    entries = gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one", "off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    )
    assert len(entries) == 1
    assert telemetry.emitted_by_mode == {"off_by_one": 1}
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "duplicate-mode"): 1,
    }


def test_gen_via_mutation_lib_collapses_duplicate_inputs(monkeypatch):
    gcc_bin = mlib._resolved_gcc()
    if gcc_bin is None:
        pytest.skip("gcc not available")
    real_run = mlib.subprocess.run
    runtime_calls = 0

    def counted_run(*args, **kwargs):
        nonlocal runtime_calls
        command = args[0]
        if len(command) == 2 and command[0].endswith("a.out"):
            runtime_calls += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(mlib.subprocess, "run", counted_run)
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        signature="int f_0(int value)",
        entry_fn="f_0",
        oracle=lambda value: value,
        sample_inputs=(1, 1),
        original_code="int f_0(int value) { return value; }",
        positive_quad={
            "code": "int f_0(int value) { return value; }",
            "testbench": "",
            "instruction": "",
            "reasoning": "",
            "topic": "",
        },
    )

    entries = gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1, 1),
        telemetry=telemetry,
    )
    assert len(entries) == 1
    assert runtime_calls == 1
    assert telemetry.emitted_by_mode == {"off_by_one": 1}
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "duplicate-sample-input"): 1,
        ("off_by_one", "duplicate-test-input"): 1,
    }


def test_gen_via_mutation_lib_rejects_duplicate_input_oracle_drift(
    monkeypatch,
):
    class DriftingDuplicateMutator:
        failure_mode = "off_by_one"

        def applicable_to(self, ctx):
            return True

        def mutate_oracle(self, ctx):
            values = iter((1, 2))
            return lambda _: next(values)

        def mutate_code(self, ctx, original_code):
            return "int f(int value) { return value; }"

    monkeypatch.setitem(
        mlib.MUTATORS, "off_by_one", DriftingDuplicateMutator(),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("drifting duplicate reached parity"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(oracle=lambda _: 0, sample_inputs=(1, 1))
    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1, 1),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "duplicate-sample-input"): 1,
        ("off_by_one", "duplicate-test-input"): 1,
        ("off_by_one", "duplicate-input-oracle-drift"): 1,
    }


def test_gen_via_mutation_lib_isolates_applicability_error(monkeypatch):
    class BrokenApplicabilityMutator:
        failure_mode = "off_by_one"

        def applicable_to(self, ctx):
            raise RuntimeError("bad declaration")

        def mutate_oracle(self, ctx):
            return lambda value: value + 1

        def mutate_code(self, ctx, original_code):
            return original_code

    monkeypatch.setitem(
        mlib.MUTATORS, "off_by_one", BrokenApplicabilityMutator(),
    )
    telemetry = GenTelemetry()
    assert gen_via_mutation_lib(
        ctx=FamilyContext(oracle=lambda value: value, sample_inputs=(1,)),
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "applicable-to-error:RuntimeError"): 1,
    }


def test_gen_via_mutation_lib_isolates_hook_lookup_error(monkeypatch):
    class BrokenHooks(dict):
        def get(self, key, default=None):
            raise KeyError(key)

    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: pytest.fail("broken lookup reached parity"),
    )
    telemetry = GenTelemetry()
    ctx = FamilyContext(
        oracle=lambda value: value,
        sample_inputs=(1,),
        original_code="int f(int value) { return value; }",
        positive_quad={"code": "int f(int value) { return value; }"},
        code_mutation_hooks=BrokenHooks(),
    )
    assert gen_via_mutation_lib(
        ctx=ctx,
        applicable_modes=["off_by_one"],
        test_inputs=(1,),
        telemetry=telemetry,
    ) == []
    assert telemetry.skipped_by_mode_and_reason == {
        ("off_by_one", "mutate-code-error:KeyError"): 1,
    }


# --------------------------------------------------------------------------- #
# Phase 1a — Contract validation (unchanged behavior)                         #
# --------------------------------------------------------------------------- #
def test_gen_via_mutation_lib_raises_on_unknown_mode():
    ctx = FamilyContext(oracle=lambda x: x, sample_inputs=(1,))
    with pytest.raises(ValueError, match="not in the iter-2 taxonomy"):
        gen_via_mutation_lib(
            ctx=ctx, applicable_modes=["fabricated_unknown_mode"], test_inputs=(1,),
        )


def test_gen_via_mutation_lib_raises_when_oracle_missing():
    ctx = FamilyContext(oracle=None, sample_inputs=(1, 2))
    with pytest.raises(ValueError, match="ctx.oracle is required"):
        gen_via_mutation_lib(
            ctx=ctx, applicable_modes=["off_by_one"], test_inputs=(1, 2),
        )


# --------------------------------------------------------------------------- #
# Phase 1b — TestEntry.code field validation (sample_test_entry contract)     #
# --------------------------------------------------------------------------- #
def test_testentry_positive_must_not_carry_code():
    """Positive entries reuse sample's correct code at the consumer seam;
    carrying it on the entry would duplicate at wrong layer or corrupt the
    chosen/rejected partition."""
    with pytest.raises(ValueError, match="polarity='positive' must not carry `code`"):
        TestEntry(
            input=0, expected=0, discriminates_because="x",
            polarity="positive", code="int f() { return 0; }",
        )


def test_testentry_negative_may_carry_code():
    """Negatives MAY carry the buggy code (lead's contract: rejected payload)."""
    entry = TestEntry(
        input=0, expected=1, discriminates_because="off_by_one:0",
        polarity="negative", spec_failure_mode="off_by_one",
        code="int f() { return 1; }",
    )
    assert entry.code == "int f() { return 1; }"


def test_testentry_negative_may_omit_code_for_back_compat():
    """For pure-oracle Phase 1a callers (no mutate_code) or testing flows,
    negatives can omit `code` (defaults to None). Production path enforces
    presence at the storage gate, not the dataclass."""
    entry = TestEntry(
        input=0, expected=1, discriminates_because="off_by_one:0",
        polarity="negative", spec_failure_mode="off_by_one",
    )
    assert entry.code is None


def test_testentry_from_dict_preserves_code():
    """JSONL round-trip preserves the code field for negatives."""
    from sample_test_entry import from_dict
    d = {
        "input": 0, "expected": 1, "discriminates_because": "x",
        "polarity": "negative", "spec_failure_mode": "off_by_one",
        "code": "int f() { return 1; }",
    }
    entry = from_dict(d)
    assert entry.code == "int f() { return 1; }"


def test_testentry_stamp_verified_preserves_code():
    """stamp_verified copies the code field to the returned TestEntry."""
    from sample_test_entry import stamp_verified
    e = TestEntry(
        input=0, expected=1, discriminates_because="x",
        polarity="negative", spec_failure_mode="off_by_one",
        code="int f() { return 1; }",
    )
    stamped = stamp_verified(e, admitted=False)
    assert stamped.code == "int f() { return 1; }"
    assert stamped.verified_admitted is False


# --------------------------------------------------------------------------- #
# Phase 1a — Family-side integration (UPDATED for Phase 1b gates)             #
# --------------------------------------------------------------------------- #
def test_family_clamp_gen_negatives_attribute_attached():
    import family_clamp
    assert callable(getattr(family_clamp.family_clamp, "gen_negatives", None))


def test_family_clamp_gen_negatives_with_mocked_gates_emits_entries(monkeypatch):
    """End-to-end family-side: mocked check-(2)+check-(3) gates pass →
    family_clamp produces negatives with code field via shared mutation lib.
    Tests the family-side wiring (positive_quad + original_code threading),
    not the real gates (those are tested separately in the integration test)."""
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    import family_clamp
    entries = family_clamp.family_clamp.gen_negatives(idx=0, complexity=0)
    assert len(entries) > 0
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["spec_failure_mode"] in {"off_by_one", "wrong_arithmetic_op"}
        assert e["code"] is not None
        assert e["verified_admitted"] is False


def test_family_clamp_gen_negatives_real_gates_integration():
    """INTEGRATION TEST (slow; depends on gcc + admit_c_quad availability).
    Runs the REAL check-(2)+check-(3) gates against family_clamp at idx=0,
    complexity=0. Validates the Phase 1b production path end-to-end.

    Post-entry-scope-fix expectation: this should now EMIT real negatives
    (Phase 1b initial version was emitting ZERO due to helper-return
    propagation; entry-scoping makes the entry output uniformly off-by-1
    so check-(2) passes). Empirical refutation of the all-returns default →
    entry-scope fix lands here as a passing assertion."""
    if not gcc_available():
        pytest.skip("gcc not available; LOUD-skip in production")
    import family_clamp
    telemetry = GenTelemetry()
    entries = family_clamp.family_clamp.gen_negatives(
        idx=0, complexity=0, telemetry=telemetry,
    )
    # Either entries emit (gates pass on real code) OR they LOUD-skip with
    # specific named reasons (gates correctly reject); silent-zero is the
    # forbidden state. Validate one of the two outcomes.
    if not entries:
        # Must be LOUD-skipped with named reasons, not silent
        assert len(telemetry.skipped_by_mode_and_reason) > 0, \
            "no entries AND no telemetry skips = silent failure (forbidden)"
    else:
        # If entries flow, all carry valid Phase 1b shape
        for e in entries:
            assert e["polarity"] == "negative"
            assert e["spec_failure_mode"] in {"off_by_one", "wrong_arithmetic_op"}
            assert e["code"] is not None
            assert e["verified_admitted"] is False


def test_family_clamp_gen_negatives_post_entry_scope_emits_offbyone_negatives():
    """POST-ENTRY-SCOPE expectation: after lead's T17:30Z concession + agent's
    entry-function-scope fix lands, family_clamp's off_by_one mutation should
    PASS check-(2) parity (entry output uniformly off-by-1 = mutated oracle's
    +1 prediction) → real negatives emit.

    This test would FAIL on the original Phase 1b (all-returns); passes on
    the entry-scoped version. Empirical pin on the fix."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_clamp
    telemetry = GenTelemetry()
    entries = family_clamp.family_clamp.gen_negatives(
        idx=0, complexity=0, telemetry=telemetry,
    )
    # Post-fix: at least off_by_one should produce real negatives
    off_by_one_emitted = telemetry.emitted_by_mode.get("off_by_one", 0)
    assert off_by_one_emitted >= 1, (
        f"entry-scope fix should make off_by_one PASS check-(2) on family_clamp; "
        f"telemetry={telemetry.summary()}"
    )
    # And there should be actual negative entries with the off_by_one mode
    obo_negatives = [e for e in entries if e["spec_failure_mode"] == "off_by_one"]
    assert len(obo_negatives) > 0, "off_by_one telemetry emitted but no entries returned"
    for e in obo_negatives:
        # Each negative carries the buggy code (mutated entry); helpers unchanged
        assert e["code"] is not None
        assert "static int clamp_0" in e["code"], "helper signature preserved"
        # Entry function's return has the +1 mutation
        assert "+ 1;" in e["code"]
