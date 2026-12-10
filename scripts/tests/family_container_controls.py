"""Hardened immutable-image execution for family mutation control cases."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
from typing import Any, Sequence


_IMMUTABLE_IMAGE = re.compile(r"sha256:[0-9a-f]{64}\Z")


def assert_single_int_controls_in_sandbox(
    *,
    engine_module: Any,
    image: str,
    code: str,
    entry_fn: str,
    cases: Sequence[tuple[int, int]],
) -> None:
    """Compile and execute exact single-int controls only in the hardened image."""
    assert _IMMUTABLE_IMAGE.fullmatch(image), image
    assert cases
    assertions = "\n".join(
        f"    assert({entry_fn}({input_value}) == {expected});"
        for input_value, expected in cases
    )
    source = (
        code
        + "\n#include <assert.h>\n"
        + "int main(void) {\n"
        + assertions
        + "\n    return 0;\n}\n"
    )
    verifier = engine_module.VerificationEngine(
        container_mode=True,
        container_image=image,
    )
    with tempfile.TemporaryDirectory(prefix="cmodels-family-controls-") as temp:
        root = Path(temp)
        source_path = root / "controls.c"
        binary_path = root / "controls"
        source_path.write_text(source, encoding="utf-8")
        compiled = verifier._gcc_run(
            "gcc",
            [
                *verifier._STD_COMPILE_FLAGS,
                "-O1",
                "-fanalyzer",
                source_path.name,
                "-o",
                binary_path.name,
                *verifier._SANITIZER_STATIC_LINK_FLAGS,
            ],
            True,
            str(root),
            timeout=30,
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        executed = verifier._safe_run_binary(
            str(binary_path), True, report_status=True)
        assert executed is not None
        returncode, stdout, stderr, status = executed
        assert status == "completed", (status, stdout, stderr)
        assert returncode == 0, stdout + stderr
