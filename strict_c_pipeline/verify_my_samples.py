"""Manual spot-check for hand-written C samples in my_samples.json.

This is a DEVELOPER convenience that only REPORTS verification. It deliberately does
NOT write to any verified/gold dataset -- gold admission must go through the gated
pipeline (orchestrator / admit_c_quad: compiler oracle + reasoning gate + testbench
adequacy), never a manual script.

A previous version ran samples on the HOST (container_mode=False) and appended them to
data/verified/high_fidelity_c_gold.json (and a hard-coded personal macOS path) on
compiler success ALONE -- bypassing the reasoning/adequacy gates. That gold-writing was
removed; this tool now sandboxes execution and writes nothing.
"""
import json
import os
import sys

sys.path.append(os.path.abspath('.'))

from src.verification.engine import VerificationEngine, admit_c_quad

# F2 SSOT migration (codex T02:20Z triage): use SSOT for verified-dataset shape
# awareness. Default input is my_samples.json (developer hand-written quads as
# bare array), but SSOT's load_verified_dataset accepts both legacy bare-array
# AND v2 wrapper — so spot-checking a real verified dataset works too without
# this script silently mis-reading a v2 wrapper as dict.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import load_verified_dataset  # noqa: E402


def verify_my_samples(path: str = "my_samples.json") -> None:
    # Default = fail-closed sandbox (set STRICT_C_SANDBOX=off only for trusted local runs).
    verifier = VerificationEngine()
    records = load_verified_dataset(path)

    admitted = 0
    for record in records:
        # Per codex F2 catch (T02:50Z): records from a real verified dataset wrap
        # the actual code/testbench/instruction fields in a `quadruplet` field that
        # admit_c_quad reads. my_samples.json (developer hand-written) is typically
        # bare quads at top level, but a real verified dataset wraps them. Unwrap
        # defensively: prefer the `quadruplet` field if present, else treat the
        # record itself as the quad. Matches the pattern in merge_verified_samples.
        # sample_key + admit_output_candidates.item_quad.
        q = record.get("quadruplet", record) if isinstance(record, dict) else {}
        if not isinstance(q, dict):
            q = {}
        res = admit_c_quad(verifier, q)            # full gate: oracle + reasoning + adequacy
        label = q.get("topic") or q.get("instruction") or "?"
        if res["admitted"]:
            admitted += 1
            print(f"  [ADMITTED] {str(label)[:60]}")
        else:
            v = res.get("verification") or {}
            reason = (v.get("errors") or ["failed reasoning/adequacy gate"])[0]
            print(f"  [rejected] {str(label)[:60]} -- {str(reason)[:140]}")

    print(f"\n{admitted}/{len(records)} would be admitted (oracle + reasoning + adequacy).")
    print("This tool writes NO gold. Run the gated pipeline to produce verified data.")


if __name__ == "__main__":
    verify_my_samples()
