"""Structured-IR paraphrase renderer A for validity/breadth anchors."""

from __future__ import annotations

from typing import Any, Mapping


PROOF_LINEAGE = "structured-ir-roundtrip-a-v1"


def render(ir: Mapping[str, Any]) -> str:
    """Render one materially reworded contract from canonical semantic fields."""
    signature = ir["signature"]
    kind = ir["kind"]
    if kind == "bounded_audit":
        helpers = ", ".join(ir["helpers"][:-1]) + ", and " + ir["helpers"][-1]
        return (
            f"For {signature}, reduce seed modulo {ir['normalization_modulus']}; "
            f"construct a bounded {ir['state_description']} containing "
            f"{ir['item_count']} items; invoke helpers {helpers} in that order; "
            "return the modular audit checksum.")
    if kind == "dag_layers":
        return (
            f"For {signature}, normalize seed modulo {ir['normalization_modulus']}; "
            f"create a forward-only DAG with {ir['vertex_count']} vertices and "
            f"include edge i->j exactly when {ir['edge_formula']} equals zero; "
            f"return {ir['result_expression']}.")
    if kind == "state_checksum":
        return (
            f"For {signature}, normalize seed modulo {ir['normalization_modulus']}; "
            f"initialize the state as {ir['initial_state_expression']}; generate "
            f"{ir['symbol_count']} symbols using {ir['symbol_expression']}; update "
            f"with {ir['update_expression']}; accumulate "
            f"{ir['accumulation_expression']}; return {ir['result_expression']}.")
    if kind == "grid_paths":
        return (
            f"For {signature}, normalize seed modulo {ir['normalization_modulus']}; "
            f"construct a {ir['rows']}x{ir['columns']} grid and block every "
            f"non-end cell (r,c) for which {ir['blocked_expression']} equals zero; "
            f"count open-start-to-open-end paths using only {ir['moves']} moves; "
            f"return {ir['result_expression']}.")
    if kind == "interval_union":
        return (
            f"For {signature}, normalize seed modulo {ir['normalization_modulus']}; "
            f"create {ir['interval_count']} half-open intervals with start "
            f"{ir['start_expression']} and length {ir['length_expression']}; "
            "insertion-sort by start; merge overlaps; return "
            f"{ir['result_expression']}.")
    raise ValueError(f"unsupported paraphrase semantic kind: {kind!r}")
