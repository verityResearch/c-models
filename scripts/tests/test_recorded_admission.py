import copy

import pytest

import teacher_judge_domain as d

IMAGE = "cmodels-strict-c-verifier@sha256:" + "a" * 64
CAND = {"instruction": "Implement f.", "code": "int f(void){return 1;}", "testbench": "int main(void){return 0;}",
        "evidence": "Returns one."}
TASK = {"domain": "strict_c", "instruction": "Implement f.", "validator_sha256": "b" * 64}
BINDING = "c" * 64


def admission(**over):
    a = {"source": d.RECORDED_SOURCE, "sample_key": "d" * 64, "quad_sha256": d.candidate_quad_sha256(CAND),
         "attempts": 1, "admitted_file_sha256": "e" * 64,
         "verification": {"success": True, "failure_kind": None,
                          "layers": {"static_analysis": True, "compilation": True, "execution": True, "fuzzing": None},
                          "discrimination": {"discriminates": True, "conclusive": True, "errors": []}}}
    a.update(over)
    return a


def report(adm=None, cand=None):
    return d.strict_c_recorded_evidence(TASK, cand or CAND, binding=BINDING, admission=adm or admission(), image=IMAGE)


def test_a_clean_recorded_admission_gives_a_pass_report_bound_to_the_candidate():
    r = report()
    assert r["status"] == "pass" and r["scope"] == "domain" and r["binding"] == BINDING
    assert r["oracle_mode"] == "recorded_analyzer_admission" and r["sandbox_image"] == IMAGE
    assert r["oracle_report"]["recorded_admission"]["quad_sha256"] == d.candidate_quad_sha256(CAND)


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(source="something_else"),
    lambda a: a["verification"].update(success=False),
    lambda a: a["verification"].update(failure_kind="testbench_failed"),
    lambda a: a["verification"]["layers"].update(execution=False),
    lambda a: a["verification"]["layers"].pop("compilation"),
    lambda a: a["verification"]["discrimination"].update(conclusive=False),
    lambda a: a["verification"]["discrimination"].update(discriminates=False),
    lambda a: a.update(sample_key="xyz"),
    lambda a: a.pop("verification"),
])
def test_anything_short_of_a_full_recorded_pass_is_rejected(mutate):
    adm = admission()
    mutate(adm)
    with pytest.raises(ValueError):
        report(adm)


def test_a_record_for_different_bytes_is_rejected():
    for field in ("code", "testbench", "evidence", "instruction"):
        cand = copy.deepcopy(CAND)
        cand[field] += " "
        task = {**TASK, "instruction": cand["instruction"]}
        with pytest.raises(ValueError):
            d.strict_c_recorded_evidence(task, cand, binding=BINDING, admission=admission(), image=IMAGE)


def test_image_binding_and_domain_are_still_checked():
    with pytest.raises(ValueError):
        d.strict_c_recorded_evidence(TASK, CAND, binding=BINDING, admission=admission(), image="cmodels-strict-c-verifier:ubuntu24")
    with pytest.raises(ValueError):
        d.strict_c_recorded_evidence({**TASK, "domain": "english"}, CAND, binding=BINDING, admission=admission(), image=IMAGE)
