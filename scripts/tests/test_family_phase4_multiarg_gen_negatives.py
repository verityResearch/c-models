"""Phase 4 MULTI-ARG fan-out tests — final 2 of 13 families adopted.

  - family_sum_n: 3-int weighted-sum (first multi-arg adoption; validates
    the shared mutation_library handles multi-arg signatures end-to-end
    without SSOT refactor; tuple inputs propagate through _compile_and_run's
    comma-separated driver and check-(2) + check-(3) gates as usual)
  - family_median3: 3-int median-tracking (second multi-arg)

After this commit, 13 of 13 axis-A families adopted. Phase 4 fan-out complete.
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available


MULTIARG_FAMILIES = ["family_sum_n", "family_median3"]


@pytest.mark.parametrize("family_name", MULTIARG_FAMILIES)
def test_gen_negatives_attribute_attached(family_name):
    import importlib
    fam_module = importlib.import_module(family_name)
    fam_obj = getattr(fam_module, family_name)
    assert callable(getattr(fam_obj, "gen_negatives", None))


@pytest.mark.parametrize("family_name", MULTIARG_FAMILIES)
def test_gen_negatives_with_mocked_gates_emits(family_name, monkeypatch):
    """Family-side wiring with mocked gates: validates tuple-input oracle
    lambda + sample_inputs as tuple-of-lists works through gen_via_mutation_lib."""
    import importlib
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    fam_module = importlib.import_module(family_name)
    fam_obj = getattr(fam_module, family_name)
    entries = fam_obj.gen_negatives(idx=0, complexity=0)
    assert len(entries) > 0
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
        assert e["verified_admitted"] is False
        # Multi-arg: input is a list of 3 ints
        assert isinstance(e["input"], list)
        assert len(e["input"]) == 3


@pytest.mark.parametrize("family_name", MULTIARG_FAMILIES)
def test_real_gates_integration_emits_real_negatives(family_name):
    """Empirical-pin: real gcc+admit_c_quad on a multi-arg signature exercises
    _compile_and_run's multi-arg driver path. Zero emissions are a hard
    regression for these empirically pinned families."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import importlib
    fam_module = importlib.import_module(family_name)
    fam_obj = getattr(fam_module, family_name)
    all_telemetry = []
    all_entries = []
    for complexity in [0, 1, 2, 3]:
        telemetry = GenTelemetry()
        entries = fam_obj.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)
        all_telemetry.append((complexity, telemetry))
        all_entries.extend(entries)
        if telemetry.emitted_by_mode:
            break
    total_emits = sum(sum(t.emitted_by_mode.values()) for _, t in all_telemetry)
    if total_emits == 0:
        skip_summary = "\n".join(
            f"  complexity={c}: {t.summary()}" for c, t in all_telemetry
        )
        pytest.fail(
            f"{family_name} regressed to zero real negative emissions across "
            f"complexities 0..3.\n{skip_summary}"
        )
    for e in all_entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
        assert isinstance(e["input"], list)
        assert len(e["input"]) == 3
