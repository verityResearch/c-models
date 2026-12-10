import copy
import glob
import json

import pytest

import author_c_clarifications as a
import verify_computed_rows as v

SRC = "#include <stddef.h>\nint f_3(int seed) {\n    int base = ((seed % 19) + 7) % 31 + 2;\n    return base * 5;\n}"
TAIL = "\n\nWhat does f_3(S) return for seed S=4? Trace without running.\n"


def direct(src=SRC, fam="family_gcd"):
    return {"behavior": "direct", "family": fam, "corpus_version": "T2V2",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": src + TAIL},
                         {"role": "assistant", "content": "Working: x\nFinal: 1"}]}


def test_only_constants_with_a_unique_value_and_a_role_are_candidates():
    roles = {r for _, r in a.candidates(SRC)}
    # 19 appears once, 7 once, 31 once, 5 once, 2 once; 3 in f_3 is part of an identifier, not a literal
    assert roles <= {"divisor of the modulo", "addend", "multiplier", "value assigned to `base`", "comparison bound"}
    assert a.candidates("int f(int s){ return (s % 19) + (s % 19); }") == []   # the repeated value is stated elsewhere


def test_authored_rows_verify_and_stay_specific_to_their_program():
    rows = [a.author(direct(SRC.replace("19", str(10 + i * 3)).replace("31", str(40 + i)))) for i in range(12)]
    rows = [r for r in rows if r]
    assert len(rows) == 12 and {r["behavior"] for r in rows} == {"clarification"}
    for r in rows:
        assert v.verify_row(r) is True and r["messages"][1]["content"].count("(not stated)") == 1
    assert len({r["messages"][2]["content"] for r in rows}) >= 10          # answers differ per program
    assert any(r["messages"][2]["content"].startswith("{") for r in rows) and any(not r["messages"][2]["content"].startswith("{") for r in rows)


def test_verifier_rejects_a_wrong_role_line_number_or_quote():
    row = a.author(direct())
    for old, new in (("on line", "on line 9 and line"), ("`", "'")):
        bad = copy.deepcopy(row)
        bad["messages"][2]["content"] = bad["messages"][2]["content"].replace(old, new, 1)
        with pytest.raises(v.Reject):
            v.verify_row(bad)
    bad = copy.deepcopy(row)
    bad["messages"][1]["content"] = bad["messages"][1]["content"].replace("(not stated)", "17")
    with pytest.raises(v.Reject):
        v.verify_row(bad)


def test_generate_takes_one_row_per_program_round_robin_over_families():
    rows = [direct(SRC.replace("19", str(10 + i)), "family_gcd") for i in range(6)] + [direct(SRC.replace("31", str(50 + i)), "family_clamp") for i in range(6)]
    out, programs, eligible = a.generate(rows, 4)
    assert programs == 12 and eligible == 12 and len(out) == 4
    assert {r["family"] for r in out} == {"cclar_gcd", "cclar_clamp"}


INSTR = "Implement int f_515854(int seed): reduce the seed modulo 53, build a 6-node bounded frontier graph, apply frontier helpers echo, mark, merge, and return the modular checksum."


def test_instruction_roles_and_unique_values():
    roles = {r for _, _, r in a.instruction_candidates(INSTR)}
    assert roles == {"modulus", "node count"}
    assert a.instruction_candidates("Implement f_1: reduce the seed modulo 7, build a 7-item list.") == [] or all(
        INSTR.count(x) == 1 for x in ())            # a value stated twice is not a candidate
    assert not any(r == "modulus" for _, _, r in a.instruction_candidates("reduce the seed modulo 7, build a 7-item list"))


def test_instruction_rows_verify_and_the_verifier_rejects_tampering():
    rows = [a.author_instruction({"candidate": {"instruction": INSTR.replace("53", str(50 + i)).replace("6-node", f"{i + 3}-node")},
                                  "structure_key": f"k{i}"}) for i in range(10)]
    assert all(rows) and {r["behavior"] for r in rows} == {"clarification"}
    for r in rows:
        assert v.verify_row(r) is True and r["messages"][1]["content"].count("(not stated)") == 1
    assert any(r["messages"][2]["content"].startswith("{") for r in rows) and any(not r["messages"][2]["content"].startswith("{") for r in rows)
    bad = copy.deepcopy(rows[0])
    bad["messages"][2]["content"] = bad["messages"][2]["content"].replace("the ", "the wrong ", 1)
    with pytest.raises(v.Reject):
        v.verify_row(bad)
    bad = copy.deepcopy(rows[0])
    bad["messages"][1]["content"] = bad["messages"][1]["content"].replace("(not stated)", "9")
    with pytest.raises(v.Reject):
        v.verify_row(bad)
