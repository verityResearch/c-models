"""Runtime regressions for the Phase-2 k-th-smallest generator."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from phase2_families_pkg.phase2_kth_smallest import phase2_kth_smallest


def _expected_result(idx: int, complexity: int, seed: int) -> int:
    """Independent Python oracle for the generated ``f_<idx>``."""

    if complexity == 0:
        n = 6 + (idx % 4)
        mul = 1 + (idx % 9)
        add = idx % 13
        modulus = 50 + (idx % 50)
        values = sorted(
            (seed % modulus + i * mul + add) % modulus for i in range(n)
        )
        return values[seed % n]

    if complexity == 1:
        n = 8 + (idx % 5)
        mul = 1 + (idx % 9)
        add = idx % 13
        modulus = 50 + (idx % 50)
        raw = [(seed % modulus + i * mul + add) % modulus for i in range(n)]
        values = sorted(value for value in raw if value % 2 == 0) or sorted(raw)
        return values[seed % len(values)]

    if complexity == 2:
        n = 9 + (idx % 5)
        mul = 1 + (idx % 7)
        add = idx % 11
        modulus = 12 + (idx % 9)
        weight_modulus = 5 + (idx % 4)
        items = sorted(
            (
                (seed % modulus + i * mul + add) % modulus,
                (seed % weight_modulus + i) % weight_modulus + 1,
            )
            for i in range(n)
        )
        values: list[int] = []
        weights: list[int] = []
        for value, weight in items:
            if values and values[-1] == value:
                weights[-1] += weight
            else:
                values.append(value)
                weights.append(weight)
        selected = seed % len(values)
        return values[selected] + weights[selected]

    n = 7 + (idx % 5)
    mul = 1 + (idx % 9)
    add = idx % 13
    modulus = 40 + (idx % 40)
    values = sorted(
        (seed % modulus + i * mul + add) % modulus for i in range(n)
    )
    return values[seed % n]


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_floor_mod_calls_are_materialized_before_remainder_expressions(
    complexity: int,
) -> None:
    """Keep helper returns out of compound remainder provenance."""

    idx = 800 + complexity
    code = phase2_kth_smallest(idx, complexity=complexity)["code"]
    assert not any(
        f"floor_mod_{idx}(" in line and "%" in line
        for line in code.splitlines()
    )
    if complexity == 2:
        assert f"value_base = floor_mod_{idx}(seed," in code
        assert f"weight_base = floor_mod_{idx}(seed," in code
    else:
        assert f"base = floor_mod_{idx}(seed," in code
    if complexity == 1:
        assert "if ((raw[i] & 1) == 0)" in code
        assert "raw[i] % 2" not in code


@pytest.mark.parametrize("complexity", [0, 1, 2, 3])
def test_floor_mod_and_generated_function_are_exact_at_int_min(
    complexity: int, tmp_path: Path
) -> None:
    """Every generated seed reduction must be exact and defined at ``INT_MIN``."""

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available")

    idx = 900 + complexity
    sample = phase2_kth_smallest(idx, complexity=complexity)
    assert "unsigned magnitude = 0U - (unsigned)value;" in sample["code"]
    assert "-(value + 1)" not in sample["code"]
    probes = [
        f'    printf(" %zu", floor_mod_{idx}(INT_MIN, {modulus}U));'
        for modulus in range(1, 18)
    ]
    source = (
        sample["code"]
        + "\n#include <limits.h>\n#include <stdio.h>\n"
        + "int main(void) {\n"
        + '    printf("%d", INT_MIN);\n'
        + "\n".join(probes)
        + f'\n    printf(" %zu %zu %zu %d\\n", floor_mod_{idx}(INT_MIN, 0U), '
        + f"floor_mod_{idx}(-17, 5U), floor_mod_{idx}(17, 5U), "
        + f"f_{idx}(INT_MIN));\n"
        + "    return 0;\n}\n"
    )
    source_path = tmp_path / "floor_mod.c"
    binary_path = tmp_path / "floor_mod"
    source_path.write_text(source, encoding="utf-8")

    compiled = subprocess.run(
        [
            gcc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(source_path),
            "-o",
            str(binary_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    env = os.environ.copy()
    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    executed = subprocess.run(
        [str(binary_path)],
        capture_output=True,
        text=True,
        timeout=10,
        env=env,
    )
    assert executed.returncode == 0, executed.stdout + executed.stderr

    observed = [int(value) for value in executed.stdout.split()]
    int_min = observed[0]
    expected_remainders = [int_min % modulus for modulus in range(1, 18)]
    assert observed[1:18] == expected_remainders
    assert observed[18:21] == [0, (-17) % 5, 17 % 5]
    assert observed[21] == _expected_result(idx, complexity, int_min)
