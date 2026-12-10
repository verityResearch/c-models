"""Tests for verify_testpoint_generators — sp's binding rule-9 (b) parity-check.

Exercises the verifier with a SYNTHETIC family (no real-GCC dependency for the
oracle-disagreement paths; the code-vs-testpoint path is exercised via subprocess
only when GCC is available). Also checks removal of the retired fallback API.
"""
import os, sys, json, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from pathlib import Path
import subprocess
from unittest.mock import patch

from sample_test_entry import TestEntry
from verify_testpoint_generators import (
    verify_family_testpoint_generator,
)


# ---- Generator-vs-oracle path (no GCC dependency) ----


def test_import_after_cached_english_engine():
    """Resolver imports must select strict C despite another cached src tree."""
    root = Path(__file__).resolve().parents[2]
    code = """
import importlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root / 'scripts'), str(root / 'gem_pipeline')]
from src_root_loader import activate_src_root
activate_src_root('english_meaning_pipeline')
english = importlib.import_module('src.verification.engine')
assert 'english_meaning_pipeline' in english.__file__
import verify_testpoint_generators as verifier
strict = importlib.import_module('src.verification.engine')
assert pathlib.Path(strict.__file__).is_relative_to(root / 'strict_c_pipeline')
assert verifier._resolve_gcc is strict._resolve_gcc
"""
    result = subprocess.run(
        [sys.executable, '-I', '-B', '-c', code, str(root)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_parity_pass_when_generator_matches_oracle(monkeypatch):
    """If oracle(input) == testpoint.expected AND we skip the C check, the
    verifier reports passed=True with zero failures."""
    def oracle(x): return x * x
    def build(idx): return {"code": "stub"}  # never actually compiled if we mock _run_c
    def gen_tests(idx):
        return [TestEntry(input=2, expected=4, discriminates_because="interior:n=2"),
                TestEntry(input=3, expected=9, discriminates_because="boundary:n=3")]

    # Mock the subprocess call so we don't need GCC; the code-path just returns the
    # expected value (matches testpoint -> no failure added).
    with patch("verify_testpoint_generators._run_c_with_input",
               side_effect=lambda src, fn, inp: oracle(inp)):
        result = verify_family_testpoint_generator(
            family_name="family_synthetic",
            oracle=oracle,
            build_quad=build,
            gen_tests=gen_tests,
            idx_range=[0],
        )
    assert result.passed is True
    assert result.samples == 2
    assert result.failures == ()


def test_parity_fails_on_generator_disagrees_with_oracle(monkeypatch):
    """Sp's primary concern: testpoint generator returns wrong expected; oracle
    catches it BEFORE the C compile, so it works even without GCC."""
    def oracle(x): return x * x
    def build(idx): return {"code": "stub"}
    def gen_tests(idx):
        # 3*3 is 9, NOT 99 -- generator is wrong here:
        return [TestEntry(input=3, expected=99, discriminates_because="wrong")]

    with patch("verify_testpoint_generators._run_c_with_input",
               side_effect=lambda src, fn, inp: oracle(inp)):
        result = verify_family_testpoint_generator(
            family_name="family_bad_gen",
            oracle=oracle, build_quad=build, gen_tests=gen_tests, idx_range=[0],
        )
    assert result.passed is False
    assert len(result.failures) == 1
    assert "disagrees with family oracle" in result.failures[0]
    assert "expected=99" in result.failures[0]


def test_parity_fails_on_code_disagrees_with_testpoint(monkeypatch):
    """The compiler oracle catches this in production via assert; sp's contract
    requires it ALSO caught at vet time so a buggy code-generator + correct
    testpoint generator isn't trusted."""
    def oracle(x): return x * x
    def build(idx): return {"code": "stub"}
    def gen_tests(idx):
        return [TestEntry(input=3, expected=9, discriminates_because="interior:n=3")]

    # Mock the C run to return a wrong value:
    with patch("verify_testpoint_generators._run_c_with_input",
               side_effect=lambda src, fn, inp: 99):  # always wrong
        result = verify_family_testpoint_generator(
            family_name="family_bad_code",
            oracle=oracle, build_quad=build, gen_tests=gen_tests, idx_range=[0],
        )
    assert result.passed is False
    assert len(result.failures) == 1
    assert "code disagrees with testpoint" in result.failures[0]


def test_parity_fails_when_builder_raises(monkeypatch):
    """A family.build that throws is parity-blocking — operator should investigate
    before trusting any testpoints from that family."""
    def oracle(x): return x
    def build(idx): raise ValueError("intentional build crash")
    def gen_tests(idx): return [TestEntry(input=0, expected=0, discriminates_because="n=0")]

    result = verify_family_testpoint_generator(
        family_name="family_crashing_build",
        oracle=oracle, build_quad=build, gen_tests=gen_tests, idx_range=[0],
    )
    assert result.passed is False
    assert "build/gen raised ValueError" in result.failures[0]


def test_parity_fails_when_oracle_raises(monkeypatch):
    """An oracle that throws on a testpoint input is parity-blocking — the
    testpoint generator emitted an out-of-domain input."""
    def oracle(x):
        if x == 999: raise ValueError("out of domain")
        return x
    def build(idx): return {"code": "stub"}
    def gen_tests(idx):
        return [TestEntry(input=999, expected=999, discriminates_because="oor")]

    with patch("verify_testpoint_generators._run_c_with_input",
               side_effect=lambda src, fn, inp: inp):
        result = verify_family_testpoint_generator(
            family_name="family_oor_input",
            oracle=oracle, build_quad=build, gen_tests=gen_tests, idx_range=[0],
        )
    assert result.passed is False
    assert "oracle raised ValueError" in result.failures[0]


def test_fallback_api_removed():
    import verify_testpoint_generators as verifier
    for name in ("add_to_fallback_list", "is_family_on_fallback",
                 "load_fallback_list", "_FALLBACK_PATH"):
        assert not hasattr(verifier, name)
