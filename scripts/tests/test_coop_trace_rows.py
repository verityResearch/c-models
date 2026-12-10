import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trace_oracle"))
import coop_trace_rows as T  # noqa: E402


def test_calls_are_read_from_the_testbench_asserts():
    tb = "#include <assert.h>\nint f_7(int seed);\nint main(void) {\n    assert(f_7(3) == 18);\n    assert(f_7(-2) == 4);\n    assert(f_7(3) == 18);\n    assert(f_7(9) == 1);\n    return 0;\n}\n"
    assert T.calls(tb, 2) == [("f_7", "3", 18), ("f_7", "-2", 4)]      # distinct calls, in order, at most k
    assert T.calls("int main(void){return 0;}", 2) == []
    assert T.calls("assert(f_12(1, 2) == 5)", 3) == [("f_12", "1,2", 5)]
