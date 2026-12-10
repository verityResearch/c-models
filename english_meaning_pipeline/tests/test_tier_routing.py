"""Fidelity test for the tri-phase decoupling: the model tier is selected by base URL,
so the validator endpoint must reach BOTH english LLM validators (the semantic judge and
the adversarial judge), and the generator endpoint must drive the Teacher."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # english_meaning_pipeline/
from src.verification.engine import VerificationEngine
from src.generation.teacher import TeacherModel


def test_validator_base_url_routes_both_llm_validators():
    v = VerificationEngine(api_key="k", base_url="http://light:3001")
    assert v.base_url == "http://light:3001"                 # semantic _llm_judge
    assert v.adv_judge.base_url == "http://light:3001"       # adversarial judge inherits the tier


def test_generator_base_url_drives_the_teacher():
    t = TeacherModel(api_key="k", base_url="http://heavy:3000")
    assert t.base_url == "http://heavy:3000"


def test_tiers_are_independent():
    # The split is real only if generator and validator can point at different instances.
    gen = TeacherModel(api_key="k", base_url="http://heavy:3000")
    val = VerificationEngine(api_key="k", base_url="http://light:3001")
    assert gen.base_url != val.base_url
    assert val.adv_judge.base_url == val.base_url
