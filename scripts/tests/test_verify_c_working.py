import copy
import re
import shutil

import pytest

import verify_c_working as V

pytestmark = pytest.mark.skipif(not (shutil.which("gcc") and shutil.which("gdb")), reason="needs gcc and gdb")

CODE = """#include <stddef.h>
#include <stdlib.h>

static void fill_1(int *arr, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i) {
        arr[i] = ((((seed % 51) + 51) % 51 + (int)i * 2 + 1) % 51);
    }
}

int f_1(int seed) {
    size_t n = 7;
    int *arr = malloc(n * sizeof *arr);
    if (arr == NULL) return -1;
    fill_1(arr, n, seed);
    int best = arr[0];
    for (size_t i = 1; i < n; ++i) {
        if (arr[i] > best) best = arr[i];
    }
    free(arr);
    return best;
}
"""
USER = CODE + "\n\nWhat does f_1(S) return for seed S=20? Trace without running."
GOOD = ("Working: seed=20, n=7\nvalues: [21, 23, 25, 27, 29, 31, 33]\nscan for maximum:\n  best = arr[0] = 21\n"
        "  arr[1]=23 > best=21 -> best = 23\n  arr[2]=25 > best=23 -> best = 25\n  arr[3]=27 > best=25 -> best = 27\n"
        "  arr[4]=29 > best=27 -> best = 29\n  arr[5]=31 > best=29 -> best = 31\n  arr[6]=33 > best=31 -> best = 33\n"
        "maximum = 33\n\nFinal: 33")


def row(work, user=USER):
    return {"behavior": "direct", "code": CODE, "messages": [{"role": "system", "content": "s"},
            {"role": "user", "content": user}, {"role": "assistant", "content": work}]}


def test_real_trace_accepted():
    assert V.check_row(row(GOOD))


def test_fabricated_running_best_rejected():
    # the 2026-10 generator bug: shown best = value - 1 instead of the running maximum
    bad = re.sub(r"(arr\[\d\]=(\d+) > best=)\d+", lambda m: m.group(1) + str(int(m.group(2)) - 1), GOOD)
    with pytest.raises(V.Reject, match="never held"):
        V.check_row(row(bad))


def test_every_single_mutated_number_rejected():
    nums = [m for m in re.finditer(r"-?\d+", GOOD.split("Final:")[0]) if GOOD[max(0, m.start() - 4):m.start()] != "arr["]
    rejected = 0
    for m in nums:
        bad = GOOD[:m.start()] + str(int(m.group()) + 100) + GOOD[m.end():]
        try:
            V.check_row(row(bad))
        except V.Reject:
            rejected += 1
    # every value claim, list entry and assignment is checked; the only free numbers are `n=7` (held, unchanged by +100? no)
    assert rejected == len(nums), (rejected, len(nums))


def test_generic_prose_rejected():
    prose = ("Working: f_1 fills a buffer of 7 values bounded in [0, 51) by a floored modulo and scans it once for the "
             "maximum (ISO C11 6.5.8); the buffer is freed before return.\nFinal computation yields: 33\n\nFinal: 33")
    with pytest.raises(V.Reject, match="generic description"):
        V.check_row(row(prose))


def test_wrong_final_and_code_mismatch_rejected():
    with pytest.raises(V.Reject, match="Final"):
        V.check_row(row(GOOD.replace("Final: 33", "Final: 34")))
    r = row(GOOD); r["code"] = CODE.replace("% 51", "% 52")
    with pytest.raises(V.Reject, match="code field"):
        V.check_row(r)


def test_renamed_or_invented_variable_rejected():
    w = "Working:\nbest = 21\nbest = 23\nvalues: [21, 23, 25, 27, 29, 31, 33]\nmaximum = 33\n\nFinal: 33"
    assert V.check_row(row(w))
    with pytest.raises(V.Reject, match="not a variable"):
        V.check_row(row(w.replace("best = 23", "best3 = 23")))


def test_value_held_but_out_of_sequence_rejected():
    # 25 is a value `best` held, but not right after 21 and before 29
    seq = GOOD + ""
    w = "Working:\nbest = 21\nbest = 25\nbest = 29\nbest = 33\nvalues: [21, 23, 25, 27, 29, 31, 33]\n\nFinal: 33"
    with pytest.raises(V.Reject, match="consecutive"):
        V.check_row(row(w))
