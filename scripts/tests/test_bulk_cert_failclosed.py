"""codex audit Finding 1 (CRITICAL): a SAMPLED family certificate must NOT unlock per-row-GCC-free bulk
training rows. bulk_convert_certified.certified_indices trusts a family for bulk conversion ONLY when its
cert record is an EXHAUSTIVE pass; sampled / legacy-no-exhaustive-key / failed certs are flagged (fail-closed),
so an unswept family can never stream into bulk_train.jsonl without admit_c_quad."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "strict_c_pipeline"))   # bulk_convert's `from src.verification...`
_spec = importlib.util.spec_from_file_location(
    "_bulk_convert_certified", os.path.join(_REPO, "scripts", "bulk_convert_certified.py"))
_bcc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bcc)
certified_indices = _bcc.certified_indices


def _cert(d, fidx, **fields):
    complexities = _bcc._expected_complexities(fidx)
    idx_range = 0
    checked = len(complexities)
    rec = {
        "cert_schema": "strict-c-family-cert-v4",
        "policy_schema": "strict-c-family-policy-v1",
        "policy_sha256": _bcc.cert_policy.current_policy_sha256(),
        "family_index": fidx,
        "name": _bcc.ALL_FAMILIES[fidx].__name__,
        "cert_type": "exhaustive_pass",
        "samples": 1,
        "idx_range": idx_range,
        "complexities": complexities,
        "checked": checked,
        "admitted": checked,
        "domain_sha256": "0" * 64,
        "failures": [],
        **fields,
    }
    with open(os.path.join(d, f"cert_{fidx:03d}_fam.json"), "w") as fh:
        json.dump(rec, fh)


class TestBulkCertFailClosed(unittest.TestCase):
    def test_only_exhaustive_certs_are_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            _cert(d, 0, certified=True, exhaustive=True)      # exhaustive pass -> trusted
            _cert(d, 1, certified=True, exhaustive=False)     # sampled pass -> flagged (the bypass codex caught)
            _cert(d, 2, certified=True)                       # legacy cert (no exhaustive key) -> flagged
            _cert(d, 3, certified=False, exhaustive=False)    # failed -> flagged
            trusted, flagged = certified_indices(d)
            self.assertEqual([t[0] for t in trusted], [0], "only the exhaustive cert is trusted")
            self.assertEqual(sorted(f[0] for f in flagged), [1, 2, 3],
                             "sampled / legacy / failed certs must all be flagged, never trusted")

    def test_exhaustive_flag_without_complete_coverage_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            _cert(d, 0, certified=True, exhaustive=True, checked=2, admitted=2)
            _cert(d, 1, certified=True, exhaustive=True, cert_type="sampled_pass")
            _cert(d, 2, certified=True, exhaustive=True, cert_schema="legacy")

            trusted, flagged = certified_indices(d)

            self.assertEqual(trusted, [])
            self.assertEqual([item[0] for item in flagged], [0, 1, 2])

    def test_unchanged_generator_with_changed_policy_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            _cert(d, 0, certified=True, exhaustive=True)
            with mock.patch.object(
                _bcc.cert_policy,
                "current_policy_sha256",
                return_value="f" * 64,
            ):
                trusted, flagged = certified_indices(d)

            self.assertEqual(trusted, [])
            self.assertEqual([item[0] for item in flagged], [0])

    def test_candidate_must_stay_inside_certificate_domain(self):
        fidx = 0
        complexities = _bcc._expected_complexities(fidx)
        rec = {
            "family_index": fidx,
            "idx_range": 0,
            "complexities": complexities,
        }
        inside = _bcc.gc.build_candidate(0, fidx, complexities[0])
        outside = _bcc.gc.build_candidate(1, fidx, complexities[0])

        self.assertTrue(_bcc._candidate_matches_certificate(inside, rec))
        self.assertFalse(_bcc._candidate_matches_certificate(outside, rec))

        spoofed = dict(inside)
        spoofed["code"] = "int forged(void){return 0;}"
        self.assertFalse(_bcc._candidate_matches_certificate(spoofed, rec))

    def test_no_trusted_topics_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "existing.jsonl"
            out.write_text("sentinel\n", encoding="utf-8")
            old_argv = sys.argv
            try:
                sys.argv = [
                    "bulk_convert_certified.py",
                    "--cert-dir", str(root / "certs"),
                    "--output-dir", str(root / "output"),
                    "--out", str(out),
                ]
                with self.assertRaises(SystemExit) as raised:
                    _bcc.main()
            finally:
                sys.argv = old_argv

            self.assertIn("no trusted family output", str(raised.exception))
            self.assertEqual(out.read_text(encoding="utf-8"), "sentinel\n")

    def test_all_dropped_rows_preserve_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            certs = root / "certs"
            certs.mkdir()
            _cert(str(certs), 0, certified=True, exhaustive=True)
            topic = root / "output" / "topic_000_fam"
            topic.mkdir(parents=True)
            (topic / "candidates_0001.jsonl").write_text(
                json.dumps({"instruction": "", "reasoning": "bad", "code": ""}) + "\n",
                encoding="utf-8",
            )
            out = root / "existing.jsonl"
            out.write_text("sentinel\n", encoding="utf-8")
            old_argv = sys.argv
            try:
                sys.argv = [
                    "bulk_convert_certified.py",
                    "--cert-dir", str(certs),
                    "--output-dir", str(root / "output"),
                    "--out", str(out),
                ]
                with mock.patch.object(
                    _bcc, "_certificate_matches_current_generator", return_value=True
                ), mock.patch.object(
                    _bcc, "_candidate_matches_certificate", return_value=True
                ), self.assertRaises(SystemExit) as raised:
                    _bcc.main()
            finally:
                sys.argv = old_argv

            self.assertIn("no admissible rows", str(raised.exception))
            self.assertEqual(out.read_text(encoding="utf-8"), "sentinel\n")

    def test_policy_drift_before_publish_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            certs = root / "certs"
            certs.mkdir()
            policy_sha256 = _bcc.cert_policy.current_policy_sha256()
            _cert(
                str(certs), 0, certified=True, exhaustive=True,
                policy_sha256=policy_sha256,
            )
            topic = root / "output" / "topic_000_fam"
            topic.mkdir(parents=True)
            candidate = _bcc.gc.build_candidate(0, family_index=0, complexity=0)
            (topic / "candidates_0001.jsonl").write_text(
                json.dumps(candidate) + "\n", encoding="utf-8"
            )
            out = root / "existing.jsonl"
            out.write_text("sentinel\n", encoding="utf-8")
            old_argv = sys.argv
            policy_results = iter([policy_sha256, policy_sha256, "f" * 64])
            try:
                sys.argv = [
                    "bulk_convert_certified.py",
                    "--cert-dir", str(certs),
                    "--output-dir", str(root / "output"),
                    "--out", str(out),
                    "--max-rows", "1",
                ]
                with mock.patch.object(
                    _bcc.cert_policy,
                    "current_policy_sha256",
                    side_effect=lambda: next(policy_results),
                ), mock.patch.object(
                    _bcc, "_certificate_matches_current_generator", return_value=True,
                ), mock.patch.object(
                    _bcc, "_candidate_matches_certificate", return_value=True,
                ), mock.patch.object(
                    _bcc, "verify_reasoning", return_value={"passed": True},
                ), self.assertRaises(SystemExit) as raised:
                    _bcc.main()
            finally:
                sys.argv = old_argv

            self.assertIn("immediately before atomic bulk publication", str(raised.exception))
            self.assertEqual(out.read_text(encoding="utf-8"), "sentinel\n")
            self.assertFalse(Path(str(out) + ".tmp").exists())

    def test_holdout_overlap_preserves_existing_bulk_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            certs = root / "certs"
            certs.mkdir()
            policy_sha256 = _bcc.cert_policy.current_policy_sha256()
            _cert(
                str(certs), 0, certified=True, exhaustive=True,
                policy_sha256=policy_sha256,
            )
            topic = root / "output" / "topic_000_fam"
            topic.mkdir(parents=True)
            holdout_path = (
                Path(_REPO)
                / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
            )
            held = json.loads(holdout_path.read_text(encoding="utf-8"))[0]
            candidate = dict(held["quadruplet"])
            (topic / "candidates_0001.jsonl").write_text(
                json.dumps(candidate) + "\n", encoding="utf-8"
            )
            out = root / "bulk.jsonl"
            out.write_text("sentinel\n", encoding="utf-8")
            old_argv = sys.argv
            try:
                sys.argv = [
                    "bulk_convert_certified.py",
                    "--cert-dir", str(certs),
                    "--output-dir", str(root / "output"),
                    "--out", str(out),
                    "--max-rows", "1",
                ]
                with mock.patch.object(
                    _bcc.cert_policy,
                    "current_policy_sha256",
                    return_value=policy_sha256,
                ), mock.patch.object(
                    _bcc, "_certificate_matches_current_generator",
                    return_value=True,
                ), mock.patch.object(
                    _bcc, "_candidate_matches_certificate",
                    return_value=True,
                ), mock.patch.object(
                    _bcc, "verify_reasoning", return_value={"passed": True},
                ), self.assertRaises(SystemExit) as raised:
                    _bcc.main()
            finally:
                sys.argv = old_argv

            self.assertIn("protected case", str(raised.exception))
            self.assertEqual(out.read_text(encoding="utf-8"), "sentinel\n")
            self.assertFalse(Path(str(out) + ".tmp").exists())

    def test_successful_bulk_row_normalizes_logic_alias_to_canonical_think(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            certs = root / "certs"
            certs.mkdir()
            policy_sha256 = _bcc.cert_policy.current_policy_sha256()
            _cert(
                str(certs), 0, certified=True, exhaustive=True,
                policy_sha256=policy_sha256,
            )
            topic = root / "output" / "topic_000_fam"
            topic.mkdir(parents=True)
            candidate = {
                "instruction": "Implement int f(void).",
                "logic": (
                    "Per ISO C11, the exact bounded derivation proves the "
                    "return value for every valid input."
                ),
                "code": "int f(void){return 0;}",
            }
            (topic / "candidates_0001.jsonl").write_text(
                json.dumps(candidate) + "\n", encoding="utf-8")
            out = root / "bulk.jsonl"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "bulk_convert_certified.py",
                    "--cert-dir", str(certs),
                    "--output-dir", str(root / "output"),
                    "--out", str(out),
                    "--max-rows", "1",
                ]
                with mock.patch.object(
                    _bcc.cert_policy,
                    "current_policy_sha256",
                    return_value=policy_sha256,
                ), mock.patch.object(
                    _bcc, "_certificate_matches_current_generator",
                    return_value=True,
                ), mock.patch.object(
                    _bcc, "_candidate_matches_certificate", return_value=True,
                ):
                    _bcc.main()
            finally:
                sys.argv = old_argv

            response = json.loads(out.read_text(encoding="utf-8"))["response"]
            self.assertTrue(response.startswith("<think>\n"))
            self.assertIn("\n</think>\nint f(void){return 0;}", response)
            self.assertNotIn("<thought>", response)


if __name__ == "__main__":
    unittest.main()
