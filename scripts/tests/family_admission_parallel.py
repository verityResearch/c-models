"""Bounded subprocess runner for independent full-admission family tiers."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


_SCRIPTS = Path(__file__).resolve().parents[1]
_RESULT_PREFIX = "__CMODELS_ADMISSION_RESULT__="
_WORKER = r"""
import importlib
import json
import sys

from mutation_library import GenTelemetry

module = importlib.import_module(sys.argv[1])
family = getattr(module, sys.argv[2])
complexity = int(sys.argv[3])
telemetry = GenTelemetry()
rows = family.gen_negatives(
    idx=0,
    complexity=complexity,
    telemetry=telemetry,
    require_admit_c_quad=True,
)
print("__CMODELS_ADMISSION_RESULT__=" + json.dumps({
    "complexity": complexity,
    "row_count": len(rows),
    "emitted_by_mode": telemetry.emitted_by_mode,
    "summary": telemetry.summary(),
}, sort_keys=True))
"""


def _parse_worker_output(stdout, expected_complexity):
    """Extract one bound result while tolerating unrelated diagnostics."""
    payloads = [
        line[len(_RESULT_PREFIX):]
        for line in stdout.splitlines()
        if line.startswith(_RESULT_PREFIX)
    ]
    if len(payloads) != 1:
        raise AssertionError(
            "admission worker must emit exactly one bound result, got "
            f"{len(payloads)}"
        )
    try:
        result = json.loads(payloads[0])
    except (TypeError, ValueError) as exc:
        raise AssertionError("admission worker emitted invalid result JSON") from exc
    if not isinstance(result, dict):
        raise AssertionError("admission worker result must be a JSON object")
    if result.get("complexity") != expected_complexity:
        raise AssertionError(
            "admission worker result complexity does not match request"
        )
    return result


def _run_tier(module_name, family_attr, complexity):
    env = os.environ.copy()
    pythonpath = [
        str(_SCRIPTS),
        str(_SCRIPTS.parent),
        str(_SCRIPTS / "topic_families"),
    ]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER,
            module_name,
            family_attr,
            str(complexity),
        ],
        cwd=_SCRIPTS,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"complexity {complexity} admission worker failed: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return _parse_worker_output(completed.stdout, complexity)


def run_full_admission_tiers(module_name, family_attr):
    """Run four independent production admissions concurrently."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_run_tier, module_name, family_attr, complexity)
            for complexity in range(4)
        ]
        return [future.result() for future in futures]
