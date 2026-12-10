"""Phase 4 batch-2 fan-out tests per Owner's GREEN LIGHT (on lead's positive A/B
result: held-out preference margin widened 8.7x, generalizes).

Three more family adoptions extending the diverse-few set:
  - family_digit_sum: modular extraction + digit manipulation shape
  - family_gcd: recursive Euclidean GCD shape
  - family_in_range: boolean range-check shape (0/1 returns)

Each ships with an empirical pin: with GCC available, every family known to
emit at HEAD must retain at least one real negative across the sweep.

Parametrized to reduce boilerplate while preserving per-family visibility
in test output.
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available


PHASE4_BATCH2_FAMILIES = ["family_digit_sum", "family_gcd", "family_in_range"]


@pytest.mark.parametrize("family_name", PHASE4_BATCH2_FAMILIES)
def test_gen_negatives_attribute_attached(family_name):
    import importlib
    fam_module = importlib.import_module(family_name)
    fam_obj = getattr(fam_module, family_name)
    assert callable(getattr(fam_obj, "gen_negatives", None))


@pytest.mark.parametrize("family_name", PHASE4_BATCH2_FAMILIES)
def test_gen_negatives_with_mocked_gates_emits(family_name, monkeypatch):
    """Family-side wiring validated with mocked gates (fast)."""
    import importlib
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity",
                        lambda *a, **kw: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects",
                        lambda *a, **kw: (True, "mocked-rejected"))
    fam_module = importlib.import_module(family_name)
    fam_obj = getattr(fam_module, family_name)
    entries = fam_obj.gen_negatives(idx=0, complexity=0)
    assert len(entries) > 0, f"{family_name}: mocked-gate test should produce entries"
    for e in entries:
        assert e["polarity"] == "negative"
        assert e["code"] is not None
        assert e["verified_admitted"] is False


@pytest.mark.parametrize("family_name", PHASE4_BATCH2_FAMILIES)
def test_real_gates_integration_emits_real_negatives(family_name):
    """Real-integration: known emitters must stay nonzero across the sweep."""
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
