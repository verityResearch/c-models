import os, stat, subprocess, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.verification.engine import (
    VerificationEngine,
    _is_compile_infrastructure_failure,
)

CODE = "int add(int a, int b){ return a + b; }"
TB = ("#include <assert.h>\n"
      "int main(void){ extern int add(int,int); assert(add(2,3)==5); return 0; }")


class TestSandboxFailClosed(unittest.TestCase):
    def test_later_compile_preserves_linked_binary_execute_bits(self):
        verifier = VerificationEngine(container_mode=True)
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, "solution")
            source = os.path.join(directory, "code.c")
            for path in (executable, source):
                with open(path, "w") as handle:
                    handle.write("fixture only; never executed")
            for initial in (0o700, 0o755, 0o777, 0o4755):
                os.chmod(executable, initial)
                os.chmod(source, 0o600)
                verifier._compile_container(
                    directory, ["gcc", "-o", "binding_solution"])
                self.assertEqual(
                    stat.S_IMODE(os.stat(executable).st_mode),
                    0o644 | (initial & 0o111))
                self.assertEqual(stat.S_IMODE(os.stat(source).st_mode), 0o644)
                verifier._compile_container(directory, ["gcc", "-fsyntax-only", "code.c"])
                self.assertEqual(
                    stat.S_IMODE(os.stat(executable).st_mode),
                    0o644 | (initial & 0o111))

    def test_container_compile_normalizes_restrictive_mount_modes(self):
        verifier = VerificationEngine(container_mode=True)
        with tempfile.TemporaryDirectory() as directory:
            include = os.path.join(directory, "tbinc")
            os.mkdir(include)
            source = os.path.join(directory, "code.c")
            header = os.path.join(include, "stdinc.h")
            object_file = os.path.join(directory, "code.o")
            for path, payload in (
                (source, "int f(void){return 1;}\n"),
                (header, "#include <stdint.h>\n"),
                (object_file, "opaque object fixture"),
            ):
                with open(path, "w") as handle:
                    handle.write(payload)
                os.chmod(path, 0o600)
            os.chmod(include, 0o700)
            os.chmod(directory, 0o700)

            verifier._compile_container(
                directory, ["gcc", "-c", "code.c", "-o", "code.o"])

            self.assertEqual(stat.S_IMODE(os.stat(directory).st_mode), 0o777)
            self.assertEqual(stat.S_IMODE(os.stat(include).st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(os.stat(source).st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(os.stat(header).st_mode), 0o644)
            self.assertEqual(
                stat.S_IMODE(os.stat(object_file).st_mode), 0o644)

    def test_primary_source_permission_denial_is_infrastructure(self):
        primary = subprocess.CompletedProcess(
            ["docker"],
            1,
            "",
            "cc1: fatal error: code.c: Permission denied\ncompilation terminated.",
        )
        candidate_include = subprocess.CompletedProcess(
            ["docker"],
            1,
            "",
            "code.c:1:10: fatal error: /root/private.h: Permission denied",
        )

        self.assertTrue(_is_compile_infrastructure_failure(primary))
        self.assertFalse(_is_compile_infrastructure_failure(candidate_include))

    def test_default_is_fail_closed_sandbox(self):
        # Unset env -> sandbox (never silent host execution for untrusted code).
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(VerificationEngine().container_mode)
        # Only an explicit opt-out selects host execution.
        for off in ("0", "false", "no", "off", "host"):
            with mock.patch.dict(os.environ, {"STRICT_C_SANDBOX": off}):
                self.assertFalse(VerificationEngine().container_mode, off)
        for on in ("", "1", "true", "yes", "on", "docker", "anything"):
            with mock.patch.dict(os.environ, {"STRICT_C_SANDBOX": on}):
                self.assertTrue(VerificationEngine().container_mode, on)
        # An explicit constructor arg always wins over the env.
        with mock.patch.dict(os.environ, {"STRICT_C_SANDBOX": "off"}):
            self.assertTrue(VerificationEngine(container_mode=True).container_mode)

    def test_default_container_image_is_gcc_bearing_project_image(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                VerificationEngine(container_mode=True).container_image,
                "cmodels-strict-c-verifier:ubuntu24",
            )

    def test_sandbox_refuses_host_execution_when_docker_absent(self):
        # container_mode=True must FAIL CLOSED when docker is missing. Audit HIGH-1 (2026-06-09) extended
        # this to the COMPILE/-fanalyzer, not just execution: untrusted code must NEVER touch host gcc (a
        # `#include "/etc/..."` would spill file bytes into gcc stderr -> errors -> logs). So with docker
        # absent, NEITHER compile nor run happens on the host -- _verdict_toolchain returns "none".
        import shutil
        v = VerificationEngine(container_mode=True)
        orig_which = shutil.which
        def side_effect(cmd, *args, **kwargs):
            if cmd == "docker":
                return None
            return orig_which(cmd, *args, **kwargs)
        with mock.patch("src.verification.engine.shutil.which", side_effect=side_effect):
            res = v.verify_c_code(CODE, TB)
        self.assertFalse(res["layers"]["compilation"])    # HIGH-1: no host compile either (was wrongly True)
        self.assertFalse(res["layers"]["execution"])      # and did NOT run
        self.assertFalse(res["success"])
        self.assertEqual(res["failure_kind"], "infrastructure_error")   # fail closed: no sandbox toolchain


if __name__ == "__main__":
    unittest.main()
