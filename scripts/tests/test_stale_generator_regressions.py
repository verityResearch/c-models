"""Defined-arithmetic and allocation-failure regressions for stale generators."""

from __future__ import annotations

import os
from math import gcd
from pathlib import Path
import re
import shutil
import subprocess
from typing import Callable

import pytest

from phase2_families_pkg.phase2_bst_height import phase2_bst_height
from phase2_families_pkg.phase2_bst_inorder_kth import phase2_bst_inorder_kth
from topic_families.family_affine import family_affine
from topic_families.family_arr_search import family_arr_search
from topic_families.family_sum_n import family_sum_n
from topic_families.family_topic_45 import family_topic_45
from topic_families.family_topic_73 import family_topic_73
from topic_families.family_topic_90 import family_topic_90


_INT_MIN = -(1 << 31)
_INT_MAX = (1 << 31) - 1
_U32_MASK = (1 << 32) - 1
_PARITY_SEEDS = (
    ("INT_MIN", _INT_MIN),
    ("INT_MAX", _INT_MAX),
    ("-257", -257),
    ("-31", -31),
    ("-1", -1),
    ("0", 0),
    ("1", 1),
    ("31", 31),
    ("257", 257),
)
_EXPECTED_ASSERTION_RE = re.compile(r"== (-?\d+)\);")
_SUM_N_PARITY_CASES = (
    ("INT_MIN, INT_MIN, INT_MIN", (_INT_MIN, _INT_MIN, _INT_MIN)),
    ("INT_MAX, INT_MAX, INT_MAX", (_INT_MAX, _INT_MAX, _INT_MAX)),
    ("INT_MIN, INT_MAX, 0", (_INT_MIN, _INT_MAX, 0)),
    ("0, INT_MIN, INT_MAX", (0, _INT_MIN, _INT_MAX)),
    ("INT_MAX, 0, INT_MIN", (_INT_MAX, 0, _INT_MIN)),
)


def _unique_bst_metrics(values: list[int]) -> tuple[int, int, set[int]]:
    """Return height, maximum width, and distinct keys for insertion order."""
    keys: list[int] = []
    left: list[int] = []
    right: list[int] = []

    def insert(root: int, key: int) -> int:
        if root == -1:
            keys.append(key)
            left.append(-1)
            right.append(-1)
            return len(keys) - 1
        if key < keys[root]:
            left[root] = insert(left[root], key)
        elif key > keys[root]:
            right[root] = insert(right[root], key)
        return root

    root = -1
    for value in values:
        root = insert(root, value)

    def height(node: int) -> int:
        if node == -1:
            return 0
        return 1 + max(height(left[node]), height(right[node]))

    width = 0
    level = [] if root == -1 else [root]
    while level:
        width = max(width, len(level))
        level = [
            child
            for node in level
            for child in (left[node], right[node])
            if child != -1
        ]
    return height(root), width, set(keys)


def _affine_expected(idx: int, complexity: int, seed: int) -> int:
    n = 5 + idx % 4
    mod = 40 + idx % 30
    k0 = 1 + idx % 7
    while gcd(k0, mod) != 1:
        k0 = 1 + k0 % 7
    c0 = idx % 11
    k1 = 1 + idx % 5
    c1 = idx % 9
    pre = [(seed % mod + i) % mod for i in range(n)]
    post = [(k0 * value + c0) % mod for value in pre]
    if complexity == 0:
        return sum(post)
    if complexity == 1:
        twice = [(k1 * value + c1) % mod for value in post]
        return sum(value for value in twice if value >= mod // 2)
    if complexity == 2:
        return sum(post[i] if i % 2 == 0 else pre[i] for i in range(n))
    threshold = sum(post) // n
    return sum(value for value in post if value <= threshold)


def _topic_90_expected(idx: int, complexity: int, seed: int) -> int:
    n = 5 + idx % 4
    mod = 17 + idx % 23
    mul = 1 + idx % 6
    add = idx % 13
    half = mod // 2
    seed_mod = seed % mod
    pairs = [
        (
            (seed_mod + i * mul + add) % mod,
            (seed_mod * 2 + i * mul) % mod - half,
        )
        for i in range(n)
    ]

    def wraps(a: int, b: int) -> int:
        return ((a & _U32_MASK) + (b & _U32_MASK)) & _U32_MASK

    def overflows(a: int, b: int) -> bool:
        mathematical = a + b
        return mathematical < _INT_MIN or mathematical > _INT_MAX

    if complexity == 0:
        total = 0
        for a, b in pairs:
            total = (total + wraps(a, b) % mod + int(overflows(a, b))) % mod
        return total
    if complexity == 1:
        total = 0
        for a, b in pairs:
            recentered_a = _INT_MAX - a
            recentered_b = b % mod + 1
            if overflows(recentered_a, recentered_b):
                total = (total + wraps(recentered_a, recentered_b) % mod) % mod
        return total

    selected_pairs = pairs
    if complexity == 3:
        selected_pairs = [
            (_INT_MAX - a, b % mod + 1)
            for a, b in pairs
        ]
    reduced_wraps = [wraps(a, b) % mod for a, b in selected_pairs]
    flags = [int(overflows(a, b)) for a, b in selected_pairs]
    wrap_total = sum(reduced_wraps) % mod
    if complexity == 2:
        return (wrap_total + sum(flags) * 7) % mod
    overflow_total = sum(
        wrap for wrap, flag in zip(reduced_wraps, flags) if flag
    ) % mod
    return (wrap_total + overflow_total) % mod


def _topic_73_expected(idx: int, complexity: int, seed: int) -> int:
    """Independent ABI-layout oracle for the topic-73 generated C."""
    n = 5 + idx % 4
    fold = 251 + idx % 13
    spin = 1 + idx % 3
    bias = idx % 7
    sizes_table = (1, 2, 4, 8)
    seed_mod = seed % 4
    sizes = [
        sizes_table[(seed_mod + i * spin + bias) % 4]
        for i in range(n)
    ]
    offsets: list[int] = []
    pads: list[int] = []
    cursor = 0
    struct_align = 1
    for size in sizes:
        aligned = (cursor + size - 1) & ~(size - 1)
        offsets.append(aligned)
        pads.append(aligned - cursor)
        cursor = aligned + size
        struct_align = max(struct_align, size)
    total_size = (cursor + struct_align - 1) & ~(struct_align - 1)

    if complexity == 0:
        return (total_size + sum(pads) + n) % fold
    if complexity == 1:
        acc = total_size % fold
        for offset, size in zip(offsets, sizes):
            if offset % 8 == 0:
                acc = (acc + offset + size) % fold
        return acc
    if complexity == 2:
        log2_align = {1: 0, 2: 1, 4: 2, 8: 3}[struct_align]
        packed = ((total_size % 32) << 3) | log2_align
        return (packed + sum(pads)) % fold

    median = sorted(sizes)[(n - 1) // 2]
    acc = sum(
        offset for offset, size in zip(offsets, sizes) if size > median
    )
    return (acc + total_size) % fold


def _sum_n_expected(
    idx: int, complexity: int, a: int, b: int, c: int
) -> int:
    """Independent weighted-sum oracle using defined pre-reduction order."""
    mod = 40 + idx % 24
    weights = (
        1 + idx % 9,
        1 + (idx + 3) % 9,
        1 + (idx + 6) % 9,
    )
    add = idx % 11
    raw = (a, b, c)
    vals = [
        (value % mod + i * 2 + add) % mod
        for i, value in enumerate(raw)
    ]

    if complexity == 0:
        return sum(weight * value for weight, value in zip(weights, vals))
    if complexity == 1:
        return sum(
            weight * value
            for weight, value in zip(weights, vals)
            if value % 3 != 0
        )
    if complexity == 2:
        weighted = sum(
            weight * value for weight, value in zip(weights, vals)
        )
        even_count = sum(value % 2 == 0 for value in vals)
        return weighted + even_count * vals[2]

    threshold = sum(vals) // len(vals)
    return sum(
        weight * value
        for weight, value in zip(weights, vals)
        if value <= threshold
    )


def _bst_inorder_expected(idx: int, complexity: int, seed: int) -> int:
    n = 7 + idx % 5
    mul = 3 + idx % 7
    add = idx % 11
    mod = 40 + idx % 30
    rank = idx % n
    values = sorted((seed % mod + i * mul + add) % mod for i in range(n))
    if complexity == 0:
        return values[rank]
    if complexity == 1:
        even = [value for value in values if value % 2 == 0]
        return -1 if not even else even[rank % len(even)]
    if complexity == 2:
        unique = sorted(set(values))
        return unique[rank % len(unique)]
    return sum(values[: rank + 1]) % mod


def _bst_height_expected(idx: int, complexity: int, seed: int) -> int:
    if complexity == 0:
        n = 8 + idx % 5
        mul = 1 + idx % 7
        add = idx % 11
        mod = 13 + idx % 7
        values = [(seed % mod + i * mul + add) % mod for i in range(n)]
        height, _width, _keys = _unique_bst_metrics(values)
        return height * 100 + seed % mod
    if complexity == 1:
        n = 10 + idx % 5
        mul = 2 + idx % 6
        add = idx % 13
        mod = 17 + idx % 6
        parity = idx % 2
        values = [
            (seed % mod + i * mul + add) % mod
            for i in range(n)
        ]
        kept = [value for value in values if value % 2 == parity]
        height, _width, _keys = _unique_bst_metrics(kept)
        return height * 10000 + len(kept) * 100 + seed % mod
    if complexity == 2:
        n = 9 + idx % 5
        mul = 1 + idx % 6
        add = idx % 9
        mod = 15 + idx % 6
        values = [(seed % mod + i * mul + add) % mod for i in range(n)]
        height, width, _keys = _unique_bst_metrics(values)
        return height * 100 + width

    n = 8 + idx % 4
    mul_a = 1 + idx % 5
    add_a = idx % 7
    mul_b = 2 + idx % 5
    add_b = idx % 11
    mod = 15 + idx % 6
    values_a = [(seed % mod + i * mul_a + add_a) % mod for i in range(n)]
    values_b = [(seed % mod + i * mul_b + add_b) % mod for i in range(n)]
    height_a, _width_a, keys_a = _unique_bst_metrics(values_a)
    height_b, _width_b, keys_b = _unique_bst_metrics(values_b)
    return height_a * 100 + height_b * 10 + len(keys_a & keys_b)


def _compile_and_run(source: str, tmp_path: Path, stem: str, *, address: bool) -> None:
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available")

    source_path = tmp_path / f"{stem}.c"
    binary_path = tmp_path / stem
    source_path.write_text(source, encoding="utf-8")
    sanitizers = "address,undefined" if address else "undefined"
    compiled = subprocess.run(
        [
            gcc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fanalyzer",
            "-O1",
            f"-fsanitize={sanitizers}",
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
    if address:
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    executed = subprocess.run(
        [str(binary_path)], capture_output=True, text=True, timeout=15, env=env
    )
    assert executed.returncode == 0, executed.stdout + executed.stderr


@pytest.mark.parametrize(
    "generator,idx,complexity",
    [
        pytest.param(
            family_arr_search, 4_000_000_600, 2, id="arr_search_wrap_witness"
        ),
        pytest.param(
            family_topic_45, 75_000_000_500, 1, id="static_assert_input_witness"
        ),
    ],
)
def test_discrimination_regression_c_matches_emitted_testbench(
    generator, idx: int, complexity: int, tmp_path: Path
) -> None:
    sample = generator(idx, complexity=complexity)
    _compile_and_run(
        sample["code"] + "\n" + sample["testbench"],
        tmp_path,
        f"{generator.__name__}_{idx}_{complexity}",
        address=False,
    )


@pytest.mark.parametrize(
    "generator,oracle",
    [
        pytest.param(family_affine, _affine_expected, id="affine"),
        pytest.param(family_topic_73, _topic_73_expected, id="topic_73"),
        pytest.param(family_topic_90, _topic_90_expected, id="topic_90"),
        pytest.param(
            phase2_bst_inorder_kth, _bst_inorder_expected, id="bst_inorder"
        ),
        pytest.param(phase2_bst_height, _bst_height_expected, id="bst_height"),
    ],
)
@pytest.mark.parametrize("complexity", range(4))
@pytest.mark.parametrize(
    "idx",
    (362, 731, 894),
    ids=["coprime_adjusted", "residue_a", "residue_b"],
)
def test_extreme_seeds_match_independent_runtime_oracle(
    generator: Callable,
    oracle: Callable[[int, int, int], int],
    complexity: int,
    idx: int,
    tmp_path: Path,
) -> None:
    sample = generator(idx, complexity=complexity)
    assertions = "\n".join(
        f"    assert(f_{idx}({expression}) == {oracle(idx, complexity, seed)});"
        for expression, seed in _PARITY_SEEDS
    )
    harness = (
        "\n#include <assert.h>\n"
        "#include <limits.h>\n"
        f"int f_{idx}(int seed);\n"
        "int main(void) {\n"
        f"{assertions}\n"
        "    return 0;\n"
        "}\n"
    )

    if generator is family_affine:
        assert "seed + (int)i" not in sample["code"]
    elif generator is family_topic_90:
        code = sample["code"]
        assert "seed * 2" not in code
        assert "int seed_rem = seed %" not in code
        assert "unsigned int seed_mod = (unsigned int)seed_rem;" not in code
        assert f"static unsigned cart_norm_{idx}(int value)" in code
        assert f"unsigned seed_cursor = cart_norm_{idx}(seed);" in code
        assert (
            f"unsigned b_cursor = cart_add_{idx}(seed_cursor, seed_cursor);"
            in code
        )
    elif generator is family_topic_73:
        code = sample["code"]
        normalization = "int seed_mod = seed % 4;"
        assert code.count(normalization) == 1
        assert "if (seed_mod < 0) seed_mod += 4;" in code
        assert "seed + (int)i" not in code
        assert code.index(normalization) < code.index("for (size_t i = 0; i < n; ++i)")
        if complexity in {0, 1, 3}:
            assert "unsigned acc" in code
            assert "return (int)acc;" in code
        if complexity == 1:
            assert "return (offset & 7) == 0;" in code
        if complexity == 3:
            assert "static unsigned sum_big_offsets_" in code
            assert "int threshold, int m" not in code
    elif generator is phase2_bst_height:
        assert "int base = seed %" in sample["code"]
        assert "if (base < 0) base +=" in sample["code"]

    _compile_and_run(
        sample["code"] + harness,
        tmp_path,
        f"{generator.__name__}_{complexity}_{idx}",
        address=False,
    )


@pytest.mark.parametrize(
    ("idx", "complexity"),
    ((400, 0), (500, 1), (600, 2), (700, 3)),
)
def test_affine_current_mapped_rows_match_independent_runtime_oracle(
    idx: int, complexity: int, tmp_path: Path
) -> None:
    """Pin exact mapped-root rows while changing only their F6 proof shape."""
    sample = family_affine(idx, complexity=complexity)
    assertions = "\n".join(
        f"    assert(f_{idx}({expression}) == "
        f"{_affine_expected(idx, complexity, seed)});"
        for expression, seed in _PARITY_SEEDS
    )
    harness = (
        "\n#include <assert.h>\n"
        "#include <limits.h>\n"
        f"int f_{idx}(int seed);\n"
        "int main(void) {\n"
        f"{assertions}\n"
        "    return 0;\n"
        "}\n"
    )

    _compile_and_run(
        sample["code"] + harness,
        tmp_path,
        f"affine_current_mapped_{complexity}_{idx}",
        address=False,
    )


@pytest.mark.parametrize("complexity", range(4))
@pytest.mark.parametrize(
    "idx", (0, 362, 791), ids=["min_params", "mixed_params", "max_params"]
)
def test_sum_n_extreme_args_match_independent_runtime_oracle(
    complexity: int, idx: int, tmp_path: Path
) -> None:
    sample = family_sum_n(idx, complexity=complexity)
    code = sample["code"]
    assert f"int base = fmod_{idx}(raw[i], {40 + idx % 24});" in code
    assert "raw[i] + (int)i" not in code
    assert "c + 2 * 2" not in code
    expected = [
        int(value)
        for value in _EXPECTED_ASSERTION_RE.findall(sample["testbench"])
    ]
    assert len(set(expected)) >= 2

    assertions = "\n".join(
        f"    assert(f_{idx}({expression}) == "
        f"{_sum_n_expected(idx, complexity, *args)});"
        for expression, args in _SUM_N_PARITY_CASES
    )
    harness = (
        "\n#include <assert.h>\n"
        "#include <limits.h>\n"
        f"int f_{idx}(int a, int b, int c);\n"
        "int main(void) {\n"
        f"{assertions}\n"
        "    return 0;\n"
        "}\n"
    )
    _compile_and_run(
        code + harness,
        tmp_path,
        f"family_sum_n_{complexity}_{idx}",
        address=False,
    )


def test_sum_n_allocation_failure_frees_partial_list(tmp_path: Path) -> None:
    idx = 791
    sample = family_sum_n(idx, complexity=3)
    args = (_INT_MIN, _INT_MAX, -1)
    expected = _sum_n_expected(idx, 3, *args)
    allocator = (
        "#include <stdlib.h>\n"
        "static size_t allocation_limit;\n"
        "static size_t allocation_calls;\n"
        "static int allocation_failed;\n"
        "static void *controlled_malloc(size_t size) {\n"
        "    if (allocation_calls == allocation_limit) {\n"
        "        allocation_failed = 1;\n"
        "        return NULL;\n"
        "    }\n"
        "    allocation_calls += 1;\n"
        "    return malloc(size);\n"
        "}\n"
        "#define malloc controlled_malloc\n"
    )
    code = sample["code"].replace("#include <stdlib.h>\n", allocator, 1)
    assert "abort(" not in code
    assert "exit(" not in code
    harness = (
        "\n#include <assert.h>\n"
        "#include <limits.h>\n"
        "int main(void) {\n"
        "    int saw_success = 0;\n"
        "    for (size_t limit = 0; limit < 8; ++limit) {\n"
        "        allocation_limit = limit;\n"
        "        allocation_calls = 0;\n"
        "        allocation_failed = 0;\n"
        f"        int result = f_{idx}(INT_MIN, INT_MAX, -1);\n"
        "        if (allocation_failed) {\n"
        "            assert(result == -1);\n"
        "        } else {\n"
        f"            assert(result == {expected});\n"
        "            saw_success = 1;\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    assert(saw_success);\n"
        "    return 0;\n"
        "}\n"
    )
    _compile_and_run(
        code + harness, tmp_path, "oom_family_sum_n", address=True
    )


def test_sum_n_testbenches_discriminate_for_full_parameter_cycle() -> None:
    for complexity in range(4):
        for idx in range(792):
            sample = family_sum_n(idx, complexity=complexity)
            expected = [
                int(value)
                for value in _EXPECTED_ASSERTION_RE.findall(sample["testbench"])
            ]
            assert len(expected) >= 3
            assert len(set(expected)) >= 2, (idx, complexity, expected)


@pytest.mark.parametrize("complexity", range(4))
def test_bst_height_testbenches_are_discriminating_for_full_index_cycle(
    complexity: int,
) -> None:
    # All generator parameters repeat within this range; every emitted bench
    # must contain at least two distinct oracle outputs.
    for idx in range(4620):
        sample = phase2_bst_height(idx, complexity=complexity)
        expected = [
            int(value)
            for value in _EXPECTED_ASSERTION_RE.findall(sample["testbench"])
        ]
        assert len(expected) >= 3
        assert len(set(expected)) >= 2, (idx, complexity, expected)


@pytest.mark.parametrize(
    "generator,index_cycle",
    [
        pytest.param(family_affine, 13860, id="affine"),
        pytest.param(family_topic_90, 3588, id="topic_90"),
    ],
)
def test_arithmetic_family_testbenches_are_discriminating_for_full_index_cycle(
    generator: Callable,
    index_cycle: int,
) -> None:
    for complexity in range(4):
        for idx in range(index_cycle):
            sample = generator(idx, complexity=complexity)
            expected = [
                int(value)
                for value in _EXPECTED_ASSERTION_RE.findall(sample["testbench"])
            ]
            assert len(expected) >= 3
            assert len(set(expected)) >= 2, (
                generator.__name__,
                idx,
                complexity,
                expected,
            )


@pytest.mark.parametrize(
    "generator,complexities,sentinel",
    [
        (phase2_bst_inorder_kth, (0, 1, 3), -2),
        (phase2_bst_height, (0, 1, 2, 3), -1),
    ],
    ids=["inorder_kth", "height"],
)
def test_heap_generators_report_oom_without_process_termination(
    generator, complexities: tuple[int, ...], sentinel: int
) -> None:
    for complexity in complexities:
        code = generator(810 + complexity, complexity=complexity)["code"]
        assert "abort(" not in code
        assert "exit(" not in code
        assert f"return {sentinel};" in code
        assert "**link" in code or "**head" in code


@pytest.mark.parametrize(
    "generator,complexity",
    [
        (phase2_bst_inorder_kth, 0),
        (phase2_bst_inorder_kth, 1),
        (phase2_bst_inorder_kth, 3),
        (phase2_bst_height, 0),
        (phase2_bst_height, 1),
        (phase2_bst_height, 2),
        (phase2_bst_height, 3),
    ],
    ids=["kth0", "kth1", "kth3", "height0", "height1", "height2", "height3"],
)
def test_every_allocation_failure_frees_partial_ownership(
    generator, complexity: int, tmp_path: Path
) -> None:
    idx = 820 + complexity
    sample = generator(idx, complexity=complexity)
    seed = -97
    if generator is phase2_bst_inorder_kth:
        expected = _bst_inorder_expected(idx, complexity, seed)
        oom_sentinel = -2
    else:
        expected = _bst_height_expected(idx, complexity, seed)
        oom_sentinel = -1
    allocator = (
        "#include <stdlib.h>\n"
        "static size_t allocation_limit;\n"
        "static size_t allocation_calls;\n"
        "static int allocation_failed;\n"
        "static void *controlled_malloc(size_t size) {\n"
        "    if (allocation_calls == allocation_limit) {\n"
        "        allocation_failed = 1;\n"
        "        return NULL;\n"
        "    }\n"
        "    allocation_calls += 1;\n"
        "    return malloc(size);\n"
        "}\n"
        "#define malloc controlled_malloc\n"
    )
    code = sample["code"].replace("#include <stdlib.h>\n", allocator, 1)
    harness = (
        "\n#include <assert.h>\n"
        "int main(void) {\n"
        "    int saw_success = 0;\n"
        "    for (size_t limit = 0; limit < 64; ++limit) {\n"
        "        allocation_limit = limit;\n"
        "        allocation_calls = 0;\n"
        "        allocation_failed = 0;\n"
        f"        int result = f_{idx}({seed});\n"
        "        if (allocation_failed) {\n"
        f"            assert(result == {oom_sentinel});\n"
        "        } else {\n"
        f"            assert(result == {expected});\n"
        "            saw_success = 1;\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    assert(saw_success);\n"
        "    return 0;\n"
        "}\n"
    )
    _compile_and_run(
        code + harness,
        tmp_path,
        f"oom_{generator.__name__}_{complexity}",
        address=True,
    )
