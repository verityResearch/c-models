#!/usr/bin/env python3
"""Offline accounting of all reserved attempts, including incomplete groups."""
import argparse
import json
import math
from pathlib import Path

from fable_gpt55_transport import usage_receipt


def complete_usage(usage, role):
    """Reject partial, nonnumeric and impossible counters, without inventing zero."""
    if not isinstance(usage, dict):
        return False
    if role == "judge":
        value = usage.get("cli_reported_tokens")
        return type(value) is int and value >= 0
    if role != "teacher":
        return False
    models = usage.get("model_usage")
    if not isinstance(models, dict) or not models:
        return False
    for model in models.values():
        if not isinstance(model, dict):
            return False
        for key in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"):
            if type(model.get(key)) is not int or model[key] < 0:
                return False
        cost = model.get("costUSD")
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            return False
    return True


def audit(root):
    if not root.is_dir():
        raise ValueError("Existing run directory required")
    attempts = []
    # Supports both a single CLI run and a multi-group controller output.
    directories = list(root.glob("call-*")) + list(root.glob("task-*/call-*"))
    for work in sorted(directories):
        if not (work / "reservation.json").exists():
            continue
        try:
            reservation = json.loads((work / "reservation.json").read_text())
            if (not isinstance(reservation, dict)
                    or reservation.get("role") not in ("teacher", "judge")
                    or not isinstance(reservation.get("phase"), str)
                    or not reservation["phase"].strip()):
                raise ValueError("Malformed reservation")
        except (OSError, ValueError):
            attempts.append({"work": str(work), "phase": None,
                "completed_output": (work / "result.json").exists(), "usage": None,
                "diagnostic": "Reservation unreadable or malformed; usage not attributed"})
            continue
        measured = None
        try:
            measured = usage_receipt(work, reservation["role"])
            if not complete_usage(measured, reservation["role"]):
                measured = None
        except (OSError, ValueError, KeyError):
            pass
        attempts.append({"work": str(work), "phase": reservation["phase"],
                         "completed_output": (work / "result.json").exists(), "usage": measured})
    totals = {"teacher_input_tokens": 0, "teacher_output_tokens": 0,
              "teacher_cost_usd": 0.0, "judge_cli_reported_tokens": 0}
    for attempt in attempts:
        usage = attempt["usage"]
        if usage is None:
            continue
        totals["judge_cli_reported_tokens"] += usage.get("cli_reported_tokens") or 0
        for model in usage.get("model_usage", {}).values():
            totals["teacher_input_tokens"] += sum(model.get(k, 0) for k in
                ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens"))
            totals["teacher_output_tokens"] += model.get("outputTokens", 0)
            totals["teacher_cost_usd"] += model.get("costUSD", 0)
    unknown = sum(row["usage"] is None for row in attempts)
    return {"run": str(root), "reserved_attempts": len(attempts), "unmeasured_attempts": unknown,
            "accounting_complete": bool(attempts) and unknown == 0,
            "totals_are_lower_bounds": unknown > 0,
            "accounting_scope": "Observed reservation directories only; not reconciled against shared ledger",
            "counter_scope": "Teacher provider counters and judge CLI summaries remain separate",
            "totals": totals, "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run), indent=2))
