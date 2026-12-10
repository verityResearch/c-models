"""Behavior-level pin per codex F2 catch (T02:50Z).

The cad125f migration of verify_my_samples.py introduced SSOT-routed loading,
but admit_c_quad reads quad.get("code") / quad.get("testbench") directly. A
real verified dataset's records are {"quadruplet": {...}, "verification": {...},
...} — passing those records directly to admit_c_quad makes EVERY record look
like an empty quad → FALSE-REJECT.

This file pins the quadruplet-unwrap fix at the behavior level by exercising
verify_my_samples on a record-wrapped input shape and asserting the gate
sees the wrapped quad fields (not empty).
"""
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import verify_my_samples


class TestVerifyMySamplesUnwrap(unittest.TestCase):
    """verify_my_samples must unwrap {"quadruplet": ...} records before
    passing to admit_c_quad — else every verified-dataset record false-rejects
    on empty quad fields (codex F2 T02:50Z)."""

    def test_record_wrapped_quads_pass_through_to_admit_unwrapped(self):
        """A record-wrapped sample (the verified-dataset shape) reaches
        admit_c_quad as the UNWRAPPED quad with code/testbench/instruction
        fields populated, not as the wrapping record with empty quad fields."""
        sample_quad = {
            "instruction": "compute add",
            "code": "int add(int a,int b){return a+b;}",
            "testbench": "int add(int,int); int main(void){return add(1,2)==3?0:1;}",
            "topic": "addition",
        }
        wrapped_record = {
            "quadruplet": sample_quad,
            "verification": {"success": True},
            "verified": True,
        }
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "samples.json")
            with open(p, "w") as f:
                json.dump([wrapped_record], f)

            seen_quads = []
            def _spy_admit(verifier, q):
                seen_quads.append(q)
                return {"admitted": True}

            with mock.patch.object(verify_my_samples, "VerificationEngine", return_value=object()), \
                 mock.patch.object(verify_my_samples, "admit_c_quad", side_effect=_spy_admit):
                verify_my_samples.verify_my_samples(p)

            self.assertEqual(len(seen_quads), 1, "should call admit_c_quad once per record")
            seen = seen_quads[0]
            # Per F2 fix: admit_c_quad sees the UNWRAPPED quad, not the wrapper.
            # Pre-fix: seen == wrapped_record → seen.get("code") == None → false-reject.
            # Post-fix: seen == sample_quad → seen.get("code") == "int add(...){return a+b;}".
            self.assertEqual(seen.get("code"), sample_quad["code"],
                             "F2 FALSE-REJECT: admit_c_quad received the wrapping record "
                             "instead of the unwrapped quad — every real verified sample "
                             "would look like an empty quad.")
            self.assertEqual(seen.get("testbench"), sample_quad["testbench"])
            self.assertEqual(seen.get("instruction"), sample_quad["instruction"])

    def test_bare_quad_records_still_work_unwrapped(self):
        """Back-compat: my_samples.json (developer hand-written bare quads at
        top level, no `quadruplet` wrapper) must STILL work after the unwrap
        fix — the record-itself fallback handles them."""
        bare_quad = {
            "instruction": "double",
            "code": "int dbl(int x){return x*2;}",
            "testbench": "int dbl(int); int main(void){return dbl(3)==6?0:1;}",
            "topic": "double",
        }
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "samples.json")
            with open(p, "w") as f:
                json.dump([bare_quad], f)

            seen_quads = []
            def _spy_admit(verifier, q):
                seen_quads.append(q)
                return {"admitted": True}

            with mock.patch.object(verify_my_samples, "VerificationEngine", return_value=object()), \
                 mock.patch.object(verify_my_samples, "admit_c_quad", side_effect=_spy_admit):
                verify_my_samples.verify_my_samples(p)

            self.assertEqual(len(seen_quads), 1)
            seen = seen_quads[0]
            # Bare quad has no `quadruplet` key → falls back to the record itself
            self.assertEqual(seen.get("code"), bare_quad["code"])
            self.assertEqual(seen.get("testbench"), bare_quad["testbench"])

    def test_non_dict_record_yields_empty_quad_safely(self):
        """Defensive: a non-dict record (malformed input) yields {} for the quad
        instead of crashing on .get(). Prevents one bad record from killing
        the whole spot-check run."""
        # The dataset will have one valid + one malformed (non-dict) entry.
        # SSOT load_verified_dataset will return the list as-is.
        bare_quad = {"instruction": "i", "code": "int f(void){return 0;}",
                     "testbench": "int f(void); int main(){return f()==0?0:1;}"}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "samples.json")
            with open(p, "w") as f:
                json.dump([bare_quad, "not-a-dict-record"], f)

            seen_quads = []
            def _spy_admit(verifier, q):
                seen_quads.append(q)
                return {"admitted": True}

            with mock.patch.object(verify_my_samples, "VerificationEngine", return_value=object()), \
                 mock.patch.object(verify_my_samples, "admit_c_quad", side_effect=_spy_admit):
                verify_my_samples.verify_my_samples(p)

            self.assertEqual(len(seen_quads), 2)
            self.assertEqual(seen_quads[0].get("code"), bare_quad["code"])
            # The non-dict record yields {} — admit_c_quad receives empty quad,
            # gracefully reports rejection downstream rather than crashing.
            self.assertEqual(seen_quads[1], {})


if __name__ == "__main__":
    unittest.main()
