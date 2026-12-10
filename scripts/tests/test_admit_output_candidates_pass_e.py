"""Per sp T09:50Z 58th-pass Pass E findings on admit_output_candidates.py (5th baseline; iter-5;
generation infrastructure). Substrate-class taxonomy strengthened to 3-ANCHOR validation via
this audit: 3 CRITICAL + 3 HIGH + 3 MED = 9 findings match MED-HIGH (3-10 range)."""
import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import admit_output_candidates
from admit_output_candidates import (
    _validate_admission_result,
    failure_kind,
    item_quad,
)


class TestAdmitOutputCandidatesPassEBoundaryValidation:
    """Pass E entry-validation per sp 58th-pass 5-pass deep audit."""

    def test_c1_item_quad_raises_on_non_dict_quadruplet_pass_e(self):
        """C1 CRITICAL Tier 1b: item_quad must raise (not silently return {})
        on non-dict quadruplet. Pre-fix `quad if isinstance(quad, dict) else {}`
        caused fingerprint collision — two malformed items both hashed to
        sample_key_from_quad({}) → silent dedup failure."""
        for bad_quad in ["string", 42, [1, 2], None]:
            item = {"quadruplet": bad_quad}
            with pytest.raises(ValueError, match="quadruplet must be dict") as exc:
                item_quad(item)
            assert "Pass E" in str(exc.value)
            assert "C1 CRITICAL" in str(exc.value)

    def test_c1_item_quad_passes_through_legitimate_dict_pass_e(self):
        """C1 back-compat: legitimate dict quadruplets pass through unchanged."""
        good_quad = {"instruction": "x", "code": "int x(void){return 0;}", "testbench": "tb"}
        assert item_quad({"quadruplet": good_quad}) == good_quad
        # Back-compat: item itself is the quad shape (no nested quadruplet key)
        assert item_quad(good_quad) == good_quad

    def test_h1_failure_kind_returns_str_or_none_per_contract(self):
        """H1 HIGH Tier 1b: failure_kind must coerce non-str values to safe
        diagnostic string. Pre-fix non-str values silently propagated into
        telemetry bucket-counter histograms."""
        # Sound case: str failure_kind
        assert failure_kind({"verification": {"failure_kind": "rejected_typecheck"}}) == "rejected_typecheck"
        # None failure_kind: still None (admit succeeded)
        assert failure_kind({"verification": {"failure_kind": None}}) is None
        assert failure_kind({"verification": {}}) is None
        assert failure_kind({}) is None
        # Non-str failure_kind → diagnostic str (not raw value)
        for bad in [42, {"nested": "dict"}, ["list"], True]:
            result = failure_kind({"verification": {"failure_kind": bad}})
            assert isinstance(result, str), f"expected str, got {type(result).__name__}"
            assert "non-str failure_kind" in result, (
                f"diagnostic must explicitly name non-str type for telemetry safety; got {result}")
            assert type(bad).__name__ in result

    def test_h1_failure_kind_handles_malformed_admission_dict_pass_e(self):
        """H1 defensive: malformed admission (non-dict / non-dict verification)
        returns None safely without crash."""
        # Non-dict admission
        assert failure_kind(None) is None
        assert failure_kind("string") is None
        assert failure_kind(42) is None
        # Non-dict verification field
        assert failure_kind({"verification": "string"}) is None
        assert failure_kind({"verification": [1, 2]}) is None

    @pytest.mark.parametrize("admitted", [None, 0, 1, "false", [], {}])
    def test_admission_result_requires_boolean_admitted(self, admitted):
        with pytest.raises(ValueError, match="'admitted' must be boolean"):
            _validate_admission_result(
                {
                    "admitted": admitted,
                    "verification": {
                        "success": False,
                        "failure_kind": "compilation",
                        "errors": [],
                    },
                },
                sample_key="a" * 64,
            )

    @pytest.mark.parametrize("success", [None, 0, 1, "true", [], {}])
    def test_admission_result_requires_boolean_verification_success(self, success):
        with pytest.raises(ValueError, match="verification.success must be boolean"):
            _validate_admission_result(
                {
                    "admitted": False,
                    "verification": {
                        "success": success,
                        "failure_kind": "compilation",
                        "errors": [],
                    },
                },
                sample_key="b" * 64,
            )

    @pytest.mark.parametrize(
        ("admitted", "success"),
        [(True, False), (False, True)],
    )
    def test_admission_result_rejects_contradictory_verdict(
        self, admitted, success
    ):
        with pytest.raises(ValueError, match="verdict is contradictory"):
            _validate_admission_result(
                {
                    "admitted": admitted,
                    "verification": {
                        "success": success,
                        "failure_kind": None if admitted else "compilation",
                        "errors": [],
                    },
                },
                sample_key="c" * 64,
            )

    @pytest.mark.parametrize("verdict", [False, True])
    def test_admission_result_accepts_matching_boolean_verdict(self, verdict):
        verification = {
            "success": verdict,
            "failure_kind": None if verdict else "compilation",
            "errors": [],
        }
        assert _validate_admission_result(
            {"admitted": verdict, "verification": verification},
            sample_key="d" * 64,
        ) == (verdict, verification)

    @pytest.mark.parametrize(
        "verification",
        [
            {"success": True, "failure_kind": "compilation", "errors": []},
            {"success": True, "failure_kind": None, "errors": ["stale"]},
            {"success": True, "failure_kind": None, "errors": "none"},
            {"success": False, "failure_kind": None, "errors": []},
            {"success": False, "failure_kind": "", "errors": []},
        ],
    )
    def test_admission_result_rejects_malformed_verification_envelope(
        self, verification
    ):
        with pytest.raises(ValueError):
            _validate_admission_result(
                {"admitted": verification["success"], "verification": verification},
                sample_key="e" * 64,
            )

    def test_contradictory_verdict_cannot_reach_verified_dataset(
        self, monkeypatch, tmp_path
    ):
        seed = tmp_path / "seed.json"
        output = tmp_path / "worker.json"
        source = tmp_path / "candidate.jsonl"
        quad = {
            "instruction": "Return zero.",
            "reasoning": "The function returns zero directly.",
            "code": "int f(void) { return 0; }",
            "testbench": (
                "#include <assert.h>\nint f(void);\n"
                "int main(void) { assert(f() == 0); return 0; }\n"
            ),
            "topic": "verdict contract",
        }
        admit_output_candidates.write_dataset_atomic(seed, [])
        source.write_text(json.dumps(quad) + "\n", encoding="utf-8")
        monkeypatch.setattr(
            admit_output_candidates,
            "admit_c_quad",
            lambda *_args, **_kwargs: {
                "admitted": "false",
                "verification": {
                    "success": False,
                    "failure_kind": "compilation",
                    "errors": ["rejected"],
                },
            },
        )
        args = argparse.Namespace(
            source=[str(source)],
            exclude=[],
            audit_log=None,
            seed=str(seed),
            out=str(output),
            target=0,
            max_new=1,
            container_image=admit_output_candidates.DEFAULT_CONTAINER_IMAGE,
            exec_memory="256m",
            host=True,
            skip_reject_log=[],
            save_every=1,
            fresh=False,
            resume=False,
            require_target=False,
        )

        with pytest.raises(ValueError, match="'admitted' must be boolean"):
            admit_output_candidates._main_locked(
                args, seed, output, sources=[source]
            )
        assert not output.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
