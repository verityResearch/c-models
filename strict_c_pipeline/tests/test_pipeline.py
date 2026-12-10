import sys
import unittest
from unittest import mock
from src.verification.engine import VerificationEngine

# LeakSanitizer's leak scan is a documented-broken platform on Apple Silicon macOS (LLVM #131678:
# detect_leaks=1 hangs / false-positives via compiler-rt's StopTheWorld; no entitlement or flag fixes
# it, reproduced across gcc AND clang). The engine forces detect_leaks=0 on macOS to avoid the hang, so
# leak DETECTION is Linux-authoritative there (ACCEPTED divergence, docs/operations/PLATFORM_DIVERGENCE.md).
# Leak-detection-dependent tests are skipped on macOS; ASan memory-error + UBSan tests still run.
_SKIP_LSAN_ON_MACOS = unittest.skipIf(sys.platform == "darwin",
                                      "LeakSanitizer leak scan is broken on Apple Silicon macOS "
                                      "(LLVM #131678); leak detection is Linux-authoritative")

class TestVerificationEngine(unittest.TestCase):
    def setUp(self):
        self.verifier = VerificationEngine(container_mode=False)  # trusted hand-written fixtures

    def test_valid_c_code(self):
        code = """
#include <stdio.h>
int main(void) {
    printf("Hello World\\n");
    return 0;
}
"""
        result = self.verifier.verify_c_code(code)
        self.assertTrue(result["success"], f"Expected success but got: {result['errors']}")

    def test_invalid_c_syntax(self):
        code = "int main(void) { return 0 }" # Missing semicolon
        result = self.verifier.verify_c_code(code)
        self.assertFalse(result["success"])
        # In multi-layered mode, Layer 1 (Static Analysis) might catch it first
        error_found = any("Error" in err for err in result["errors"])
        self.assertTrue(error_found, f"Expected an error message but got: {result['errors']}")

    @_SKIP_LSAN_ON_MACOS
    def test_memory_leak_detection(self):
        code = """
#include <stdlib.h>
#include <stdio.h>
int main(void) {
    int *p = malloc(10 * sizeof(int));
    if (p == NULL) return 1;
    p[0] = 42; 
    printf("%d\\n", p[0]);
    // p is never freed - ASan or -fanalyzer should catch this
    return 0;
}
"""
        result = self.verifier.verify_c_code(code)
        # We expect a failure due to the memory leak or static analysis
        self.assertFalse(result["success"], "Expected failure due to memory leak")
        print(f"Leak test result (Success={result['success']}), Errors: {result['errors']}")

    def test_skipped_required_layer_fails_closed(self):
        """LOW-1 (c-strict): a required gate left None must yield success=False.

        Simulate a future refactor that SKIPS the execution gate on the link path by
        patching the host-execution layer into a no-op that leaves
        result["layers"]["execution"] = None. Without the LOW-1 guard, success collapses
        to all() over the non-None layers (static_analysis + compilation), silently
        EXCLUDING the skipped gate and admitting the sample. With the guard it fails closed.
        """
        code = """
#include <stdio.h>
int main(void) {
    printf("Hello World\\n");
    return 0;
}
"""

        def _skip_execution(binary, result, fuzz=False):
            # Emulate the gate being dropped: leave the execution layer unrecorded.
            result["layers"]["execution"] = None

        with mock.patch.object(self.verifier, "_execute_on_host", side_effect=_skip_execution):
            result = self.verifier.verify_c_code(code)

        self.assertIsNone(result["layers"]["execution"])
        # static_analysis + compilation succeeded, so the unguarded all() would be True.
        self.assertTrue(result["layers"]["compilation"])
        self.assertFalse(
            result["success"],
            "A required layer left None must fail closed, not be excluded from the AND.",
        )

if __name__ == "__main__":
    unittest.main()
