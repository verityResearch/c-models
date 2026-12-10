import json
import os
import sys

# Defensive hardening per c-strict T00:44Z LOW: route the gold-dataset reads
# through SSOT so this snapshotter is v2-tolerant regardless of producer shape.
# DOXASTELE.json stays as raw json (it's a doctrine artifact, not verified-dataset).
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_SCRIPTS_DIR = _HERE
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import (  # noqa: E402
    load_verified_dataset,
    resolve_c_audit_dataset,
)


def consolidate():
    c_gold_path = resolve_c_audit_dataset(
        _REPO_ROOT, override=os.environ.get("AUDIT_DATASET")
    )
    eng_gold_path = os.path.join(_REPO_ROOT, "english_meaning_pipeline", "data", "verified",
                                 "high_fidelity_eng_gold.json")
    doxastele_path = os.path.join(_REPO_ROOT, "docs", "project",
                                   "DOXASTELE.json")
    
    snapshot = {
        "version": "1.0-snapshot",
        "metadata": {
            "description": "Savant High-Fidelity Training Snapshot (Milestone 8)",
            "total_c_samples": 0,
            "total_eng_samples": 0,
            "doxastele_version": "unknown"
        },
        "doxastele": {},
        "datasets": {
            "strict_c": [],
            "english_meaning": []
        }
    }

    if os.path.exists(doxastele_path):
        with open(doxastele_path, "r") as f:
            dox = json.load(f)
            snapshot["doxastele"] = dox
            snapshot["metadata"]["doxastele_version"] = dox.get("doxastele", {}).get("version", "1.1")

    data = load_verified_dataset(c_gold_path)  # v2-tolerant per defensive hardening
    if not data:
        raise ValueError(f"strict-C snapshot source is empty: {c_gold_path}")
    snapshot["datasets"]["strict_c"] = data
    snapshot["metadata"]["total_c_samples"] = len(data)

    if not os.path.isfile(eng_gold_path):
        raise FileNotFoundError(
            f"English snapshot source does not exist: {eng_gold_path}"
        )
    data = load_verified_dataset(eng_gold_path)  # v2-tolerant per defensive hardening
    if not data:
        raise ValueError(f"English snapshot source is empty: {eng_gold_path}")
    snapshot["datasets"]["english_meaning"] = data
    snapshot["metadata"]["total_eng_samples"] = len(data)

    output_path = os.path.join(_REPO_ROOT, "c-mod1.json")
    with open(output_path, "w") as f:
        json.dump(snapshot, f, indent=2)
    
    print(f"Consolidated {len(snapshot['datasets']['strict_c'])} C samples and {len(snapshot['datasets']['english_meaning'])} Eng samples into {output_path}")

if __name__ == "__main__":
    consolidate()
