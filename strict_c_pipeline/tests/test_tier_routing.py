"""Fidelity test for the tri-phase decoupling on the strict-C side: validation is the FREE
deterministic oracle (GCC + the regex citation gate), so there is no LLM validator to route --
only the generator (Teacher) tier is configurable, selected by base URL."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # strict_c_pipeline/
from src.generation.teacher import TeacherModel


def test_generator_base_url_drives_the_teacher():
    t = TeacherModel(api_key="k", base_url="http://heavy:3000")
    assert t.base_url == "http://heavy:3000"
