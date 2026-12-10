import json

import normalize_family_rows as n
import verify_c_trace_rows as v

SRC = "#include <stddef.h>\nint f_1(int seed) { return seed + 1; }\n"


def test_prompt_parser_reads_source_call_and_seed():
    assert v.parse_prompt(SRC + "\n\nWhat does f_1(S) return for seed S=-4? Trace without running.\n") == (SRC, "f_1", ["-4"])
    assert v.parse_prompt(SRC + "\n\nWhat does f_0(1, 2, 3) return? Trace without running.\n") == (SRC, "f_0", ["1", "2", "3"])
    assert v.parse_prompt(SRC + "\n\nWhat does f_0(x) return? Trace without running.\n") is None
    assert v.parse_prompt("not a task") is None


def test_final_line_must_be_unique():
    assert v.final_of("Working: x\nFinal: 12") == "12"
    assert v.final_of("Final: 1\nFinal: 2") is None and v.final_of("none") is None


def test_judge_accepts_only_a_matching_print_and_passing_testbench(tmp_path):
    jobs = {"r000000": ("a", "5"), "r000001": ("b", "5"), "r000002": ("c", "5"), "r000003": ("d", "5")}
    for name, (res, tb) in {"r000000": ("OK:5", "OK"), "r000001": ("OK:6", "OK"), "r000002": ("COMPILE_ERROR", "OK"),
                            "r000003": ("OK:5", "FAIL")}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "result").write_text(res)
        (tmp_path / name / "tbresult").write_text(tb)
    out = v.judge(jobs, tmp_path)
    assert out["a"] == "ok" and "printed" in out["b"] and "COMPILE_ERROR" in out["c"] and out["d"].startswith("testbench")


def test_build_jobs_writes_the_prompt_source_not_the_stored_code(tmp_path):
    prompt = SRC + "\n\nWhat does f_1(S) return for seed S=2? Trace without running.\n"
    row = {"behavior": "direct", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": prompt},
                                              {"role": "assistant", "content": "Working: x\nFinal: 3"}],
           "code": "int f_1(int seed) { return 99; }", "testbench": "int main(void){return 0;}"}
    jobs, rejected = v.build_jobs([row], tmp_path)
    assert not rejected and len(jobs) == 1
    text = (tmp_path / "r000000" / "prog.c").read_text()
    assert "seed + 1" in text and "99" not in text and "f_1(2)" in text


def test_normalize_adds_required_fields_and_drops_code_from_clarifications():
    row = {"behavior": "clarification", "family": "gcd", "code": "x", "testbench": "y", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
           "target_turn_indices": [2], "answer": 5, "trace": "t"}
    out = n.normalize(row, "gcd", "T2V2")
    assert out["corpus_version"] == "T2V2" and out["partition"] == "train" and out["domain"] == "strict_c"
    assert "code" not in out and "answer" not in out and len(out["id"]) == 64


def test_clarification_rows_become_a_json_asking_variant_and_a_plain_twin():
    import verify_computed_rows as vc
    answer = {"missing": "the modulus for the seed-base derivation", "next_action": "Ask for the modulus before computing"}
    row = {"behavior": "clarification", "family": "gcd", "target_turn_indices": [2],
           "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Implement f(((not stated))+1)."},
                        {"role": "assistant", "content": json.dumps(answer)}]}
    as_json, plain = n.clarification_variants(row, "gcd", "T2V2")
    assert "JSON" in as_json["messages"][1]["content"] or "json" in as_json["messages"][1]["content"]
    assert as_json["messages"][2]["content"] == json.dumps(answer, sort_keys=True, separators=(",", ":"))
    assert "json" not in plain["messages"][1]["content"].lower() and "not stated" in plain["messages"][2]["content"]
    assert as_json["id"] != plain["id"]
    for r in (as_json, plain):
        assert vc.check_clarification("strict_c", r["messages"][1]["content"], r["messages"][2]["content"])


def test_structure_id_ignores_constants_but_not_the_task_shape():
    def row(src, tier="T2V2"):
        return {"behavior": "direct", "messages": [{"role": "system", "content": "s"},
                {"role": "user", "content": src + "\n\nWhat does f_1(S) return for seed S=3? Trace without running.\n"},
                {"role": "assistant", "content": "Working: x\nFinal: 1"}]}
    a, b = n.normalize(row("int f_1(int s){return s % 12;}"), "gcd", "T2V2"), n.normalize(row("int f_1(int s){return s % 7;}"), "gcd", "T2V2")
    c = n.normalize(row("int f_1(int s){return s * 2;}"), "gcd", "T2V2")
    assert a["structure_id"] == b["structure_id"] and a["structure_id"] != c["structure_id"]
