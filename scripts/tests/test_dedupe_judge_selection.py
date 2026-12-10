import dedupe_judge_selection as d


def row(i, code):
    return {"id": i, "domain": "strict_c", "candidate": {"code": code, "testbench": "int main(void){return 0;}", "instruction": "i"}}


def test_exact_structure_quota_and_near_duplicates():
    filed = [row("f", "int f_1(int a){ return a * 3 + 1; }")["candidate"]]
    rows = [row("exact", "int f_1(int a){ return a * 3 + 1; }"),                  # identical to a filed sample
            row("keep", "unsigned g_7(unsigned x){ while (x > 9) x /= 2; return x; }"),
            row("keep2", "unsigned g_7(unsigned x){ while (x > 9) x /= 2; return x; }"),   # same content as keep: dropped as exact
            row("other", "long h_2(long a, long b){ return a < b ? b - a : a - b; }")]
    keep, defer, drop_exact, drop_structure = d.dedupe(rows, filed)
    assert drop_exact == ["exact", "keep2"] and keep + defer == ["keep", "other"] and not drop_structure
