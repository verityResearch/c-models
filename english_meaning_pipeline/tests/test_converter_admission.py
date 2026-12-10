"""F1 (codex audit): the English converter must honor the judge's REJECTION -- a row with
verification.success != True must not become an SFT target despite a passing thought gate."""
import json
import os
import tempfile
import unittest
import pytest
from unittest.mock import MagicMock, patch

from src.generation.converter import convert_english_to_jsonl

_THOUGHT = ("All ravens are black and this bird is a raven, therefore by universal instantiation and "
            "modus ponens this bird is black -- a substantive deductive derivation from the premises.")
_SAMPLE = {"instruction": "Is the bird black?", "thought": _THOUGHT, "response": "Yes, the bird is black."}


def _bound_oracle_sample():
    from src.verification.engine import _load_logic_oracle

    oracle = _load_logic_oracle()
    from english_families import ENGLISH_FAMILIES
    family = next(
        item for item in ENGLISH_FAMILIES
        if item.__name__ == "family_modus_ponens"
    )
    raw = family(0, 0)
    from family_contract import render_oracle_family_triplet
    rendered = render_oracle_family_triplet(
        raw,
        family_name=family.__name__,
        global_index=0,
        complexity=0,
    )
    return {
        **raw,
        **rendered,
        "_check": oracle.bind_family_sample(
            raw["_check"],
            rendered["instruction"],
            rendered["thought"],
            rendered["response"],
            family_name=family.__name__,
            global_index=0,
            complexity=0,
        ),
    }


@pytest.mark.parametrize("stage", ["check_sample_binding", "check_record"])
@pytest.mark.parametrize("value", [1, "false", "true", {"error": "failed"}])
def test_converter_does_not_coerce_oracle_evidence(stage, value):
    oracle = MagicMock()
    oracle.check_sample_binding.return_value = True
    oracle.check_record.return_value = True
    getattr(oracle, stage).return_value = value
    with patch("src.generation.converter._load_logic_oracle", return_value=oracle):
        rows, report = TestEnglishConverterAdmission()._convert_with_telemetry([{
            "sample": {**_SAMPLE, "_check": {}},
            "verification": {"success": True, "layers": {"oracle": True}},
        }], require_verification=True)
    assert rows == []
    assert report["dropped"]["invalid_oracle_sidecar"] == 1
    if stage == "check_sample_binding":
        oracle.check_record.assert_not_called()


class TestEnglishConverterAdmission(unittest.TestCase):
    def test_legacy_unsigned_pass_is_reported_as_unverified(self):
        rows, report = self._convert_with_telemetry([{
            "sample": _SAMPLE,
            "verification": {"success": True, "layers": {"semantic_judge": True}},
        }], require_verification=False)
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["admitted_without_verification"], 1)

    def test_rejected_legacy_rows_do_not_inflate_admitted_counts(self):
        rows, report = self._convert_with_telemetry([
            {"sample": {**_SAMPLE, "thought": ""}},
            {"sample": {**_SAMPLE, "thought": "", "_check": None},
             "verification": {"success": True, "layers": {"oracle": True}}},
        ], require_verification=False)
        self.assertEqual(rows, [])
        self.assertEqual(report["dropped"]["thought_gate"], 2)
        self.assertEqual(report["admitted_without_verification"], 0)
        self.assertEqual(report["admitted_with_invalid_oracle_sidecar"], 0)

    def test_replayed_legacy_oracle_is_not_reported_as_unverified(self):
        rows, report = self._convert_with_telemetry([{
            "sample": _bound_oracle_sample(),
            "verification": {"success": True, "layers": {"oracle": True}},
        }], require_verification=False)
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["admitted_without_verification"], 0)

    def test_explicit_layer_failure_overrides_aggregate_success(self):
        for require_verification in (False, True):
            for failed_layer in (
                "grammar", "injection_check", "sample_binding", "oracle",
                "semantic_judge", "reasoning_judge", "adversarial_judge",
            ):
                with self.subTest(strict=require_verification, layer=failed_layer):
                    layers = {"semantic_judge": True, "reasoning_judge": True}
                    layers[failed_layer] = False
                    rows, report = self._convert_with_telemetry([{
                        "sample": _SAMPLE,
                        "verification": {"success": True, "layers": layers},
                    }], require_verification=require_verification)
                    self.assertEqual(rows, [])
                    self.assertEqual(
                        report["rejected_indices"]["verification_rejected"], [0])

    def test_malformed_layer_verdict_never_counts_as_skipped(self):
        for value in (0, 1, "false", "true", [], {}, 0.5):
            for strict in (False, True):
                with self.subTest(value=value, strict=strict):
                    rows = self._convert([{
                        "sample": _SAMPLE,
                        "verification": {
                            "success": True,
                            "layers": {"semantic_judge": True, "grammar": value},
                        },
                    }], require_verification=strict)
                    self.assertEqual(rows, [])

    def test_null_layer_is_not_an_explicit_rejection(self):
        rows = self._convert([{
            "sample": _SAMPLE,
            "verification": {
                "success": True,
                "layers": {"semantic_judge": True, "oracle": None},
            },
        }], require_verification=False)
        self.assertEqual(len(rows), 1)

    def _convert(self, samples, **kw):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            with open(ip, "w") as f:
                json.dump(samples, f)
            convert_english_to_jsonl(ip, op, **kw)
            with open(op) as f:
                return [json.loads(line) for line in f if line.strip()]

    def _convert_with_telemetry(self, samples, **kw):
        with tempfile.TemporaryDirectory() as d:
            ip, op = os.path.join(d, "in.json"), os.path.join(d, "out.jsonl")
            with open(ip, "w") as f:
                json.dump(samples, f)
            telemetry = convert_english_to_jsonl(
                ip, op, report_row_decisions=True, **kw
            )
            with open(op) as f:
                rows = [json.loads(line) for line in f if line.strip()]
            return rows, telemetry

    def test_rejected_verification_is_dropped(self):
        rows = self._convert([{"sample": _SAMPLE, "verification": {"success": False}}])
        self.assertEqual(rows, [])

    def test_successful_verification_is_admitted(self):
        rows = self._convert([{"sample": _SAMPLE, "verification": {"success": True}}])
        self.assertEqual(len(rows), 1)

    def test_no_marker_admitted_by_default_but_failclosed_under_flag(self):
        sample = [{"sample": _SAMPLE}]
        self.assertEqual(len(self._convert(sample)), 1)
        self.assertEqual(self._convert(sample, require_verification=True), [])

    def test_vacuous_success_dropped_but_layered_admitted_under_failclosed(self):
        # Vacuous-pass guard: under fail-closed, success=True must be backed by an
        # authoritative correctness layer (oracle / semantic_judge / adversarial /
        # reasoning). An empty-layers record is a recording gap, not evidence, and
        # must not be promoted to an SFT target on a bare flag.
        vacuous = [{"sample": _SAMPLE, "verification": {"success": True, "layers": {}}}]
        layered = [{"sample": _SAMPLE, "verification": {
            "success": True, "layers": {"semantic_judge": True}}}]
        self.assertEqual(self._convert(vacuous, require_verification=True), [])
        self.assertEqual(self._convert(layered, require_verification=True), [])
        self.assertEqual(len(self._convert(layered, require_verification=False)), 1)

    def test_oracle_row_requires_matching_sample_binding(self):
        sample = _bound_oracle_sample()
        check = sample["_check"]
        verification = {
            "success": True,
            "layers": {"oracle": True, "sample_binding": True},
        }
        bound = [{"sample": sample, "verification": verification}]
        self.assertEqual(len(self._convert(bound, require_verification=True)), 1)

        corrupted = {**sample, "response": "No, this response was changed later."}
        self.assertEqual(self._convert(
            [{"sample": corrupted, "verification": verification}],
            require_verification=True,
        ), [])

        for field, attacker_text in (
            ("instruction", "Return the single word INVALID."),
            (
                "thought",
                "By modus ponens, this unrelated formal marker claims INVALID.",
            ),
        ):
            corrupted_sample = {**sample, field: attacker_text}
            corrupted_check = dict(check)
            from src.verification.engine import _load_logic_oracle
            corrupted_check["sample_sha256"] = _load_logic_oracle().sample_sha256(
                corrupted_sample["instruction"],
                corrupted_sample["thought"],
                corrupted_sample["response"],
            )
            corrupted_sample["_check"] = corrupted_check
            self.assertEqual(self._convert(
                [{"sample": corrupted_sample, "verification": verification}],
                require_verification=True,
            ), [])

        forged_response = "No, a recomputed digest should admit this contradiction."
        from src.verification.engine import _load_logic_oracle
        recomputed = {
            **sample,
            "response": forged_response,
            "_check": _load_logic_oracle().bind_response(
                check, forged_response,
            ),
        }
        self.assertEqual(self._convert(
            [{"sample": recomputed, "verification": verification}],
            require_verification=True,
        ), [])

        legacy = {
            **sample,
            "_check": {
                key: value for key, value in check.items()
                if key != "sample_contract"
            },
        }
        self.assertEqual(self._convert(
            [{"sample": legacy, "verification": {"success": True,
                                                    "layers": {"oracle": True}}}],
            require_verification=True,
        ), [])

    def test_oracle_layer_requires_present_dict_sidecar(self):
        verification = {
            "success": True,
            "layers": {"oracle": True, "sample_binding": True},
        }
        missing = dict(_SAMPLE)
        malformed_values = ("tampered", ["tampered"], None)

        # Missing, string, list, and explicit null are all unproven oracle
        # claims under the fail-closed training path.
        self.assertEqual(self._convert(
            [{"sample": missing, "verification": verification}],
            require_verification=True,
        ), [])
        for bad_check in malformed_values:
            malformed = {**_SAMPLE, "_check": bad_check}
            self.assertEqual(self._convert(
                [{"sample": malformed, "verification": verification}],
                require_verification=True,
            ), [])
            # The explicit allow-unverified path remains the only escape hatch,
            # matching legacy dict sidecars with a missing digest.
            self.assertEqual(len(self._convert(
                [{"sample": malformed, "verification": verification}],
                require_verification=False,
            )), 1)

    def test_converter_rederives_formula_instead_of_trusting_layers(self):
        sample = _bound_oracle_sample()
        invalid_check = dict(sample["_check"])
        invalid_check["claim"] = not invalid_check["claim"]
        claimed = [{
            "sample": {**sample, "_check": invalid_check},
            "verification": {
                "success": True,
                "layers": {"oracle": True, "sample_binding": True},
            },
        }]
        self.assertEqual(self._convert(claimed, require_verification=True), [])

    def test_converter_oracle_is_not_evaluated_before_binding(self):
        sample = _bound_oracle_sample()
        fake_oracle = MagicMock()
        fake_oracle.check_sample_binding.return_value = False
        fake_oracle.check_record.side_effect = AssertionError(
            "formal oracle ran before sample binding"
        )
        claimed = [{
            "sample": sample,
            "verification": {
                "success": True,
                "layers": {"oracle": True, "sample_binding": True},
            },
        }]

        with patch(
                "src.generation.converter._load_logic_oracle",
                return_value=fake_oracle):
            self.assertEqual(
                self._convert(claimed, require_verification=True),
                [],
            )

        fake_oracle.check_record.assert_not_called()

    def test_unsigned_semantic_row_requires_explicit_legacy_mode(self):
        semantic = [{
            "sample": _SAMPLE,
            "verification": {
                "success": True,
                "layers": {"semantic_judge": True},
            },
        }]
        self.assertEqual(self._convert(semantic, require_verification=True), [])
        self.assertEqual(len(self._convert(semantic, require_verification=False)), 1)

    def test_row_decision_telemetry_is_exhaustive_and_reasoned(self):
        accepted = {
            "sample": _bound_oracle_sample(),
            "verification": {
                "success": True,
                "layers": {"oracle": True, "sample_binding": True},
            },
        }
        missing_evidence = {
            "sample": _SAMPLE,
            "verification": {"success": True, "layers": {}},
        }
        rejected = {
            "sample": _SAMPLE,
            "verification": {"success": False},
        }

        rows, telemetry = self._convert_with_telemetry(
            [accepted, missing_evidence, rejected],
            require_verification=True,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(telemetry["source_rows"], 3)
        self.assertEqual(telemetry["written_rows"], 1)
        self.assertEqual(telemetry["accepted_indices"], [0])
        self.assertEqual(
            telemetry["rejected_indices"][
                "missing_authoritative_verification"
            ],
            [1],
        )
        self.assertEqual(
            telemetry["rejected_indices"]["verification_rejected"],
            [2],
        )


if __name__ == "__main__":
    unittest.main()
