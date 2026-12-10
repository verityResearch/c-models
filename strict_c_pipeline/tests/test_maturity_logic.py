import pytest
import json
from unittest.mock import MagicMock, AsyncMock

def test_outcome_classification_logic():
    """
    Test the classification logic that should be in poison_oases.py
    """
    def classify(res):
        layers = res.get("layers", {})
        if res.get("success"):
            return "oracle_gap"
        
        # Infrastructure/Timeout detection (harden to catch 'timed out')
        err_str = json.dumps(res.get("errors", [])).lower()
        if "timeout" in err_str or "timed out" in err_str:
            return "infrastructure_failure"
        if "sandbox" in err_str or "docker" in err_str:
             return "infrastructure_failure"
             
        fk = res.get("failure_kind")
        if fk in ["static_analysis", "compilation"]:
            return "invalid_mutant"
            
        # Only classify as poison detected if execution was attempted and failed
        if res.get("execution_attempted") and not res.get("success"):
            return "poison_detected"
            
        return "unknown_failure"

    # 1. Successful poison detection
    assert classify({
        "success": False,
        "execution_attempted": True,
        "layers": {"static_analysis": True, "compilation": True, "execution": False},
        "errors": ["Assertion failed"]
    }) == "poison_detected"

    # 2. Invalid mutant (compile error)
    assert classify({
        "success": False,
        "failure_kind": "compilation",
        "layers": {"static_analysis": True, "compilation": False},
        "errors": ["Syntax error"]
    }) == "invalid_mutant"

    # 3. Infrastructure failure (timeout)
    assert classify({
        "success": False,
        "failure_kind": "infrastructure_timeout",
        "layers": {"static_analysis": True, "compilation": True, "execution": False},
        "errors": ["Runtime Error: Execution timed out after 6s"]
    }) == "infrastructure_failure"

    # 4. Oracle gap (mutant passed)
    assert classify({
        "success": True,
        "layers": {"static_analysis": True, "compilation": True, "execution": True},
        "errors": []
    }) == "oracle_gap"
