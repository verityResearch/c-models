"""Structured-IR paraphrase renderer B for validity/breadth anchors."""

from __future__ import annotations

from typing import Any, Mapping


PROOF_LINEAGE = "structured-ir-roundtrip-b-v1"


def render(ir: Mapping[str, Any]) -> str:
    """Render a second independently parsed wording of one semantic record."""
    signature = ir["signature"]
    kind = ir["kind"]
    if kind == "bounded_audit":
        helpers = " | ".join(ir["helpers"])
        return (
            f"Return the modular audit checksum from {signature}. In order, take "
            f"seed modulo {ir['normalization_modulus']}, build a "
            f"{ir['item_count']}-item bounded {ir['state_description']}, and run "
            f"helper sequence [{helpers}].")
    if kind == "dag_layers":
        return (
            f"The value from {signature} is {ir['result_expression']}. Derive it "
            f"after reducing seed modulo {ir['normalization_modulus']} and forming "
            f"a {ir['vertex_count']}-vertex acyclic graph whose only edges go "
            f"forward; edge i->j exists iff {ir['edge_formula']} == 0.")
    if kind == "state_checksum":
        return (
            f"The value from {signature} is {ir['result_expression']}. Start by "
            f"reducing seed modulo {ir['normalization_modulus']} and setting state "
            f"to {ir['initial_state_expression']}; then emit {ir['symbol_count']} "
            f"symbols via {ir['symbol_expression']}, replace state via "
            f"{ir['update_expression']}, and sum {ir['accumulation_expression']}.")
    if kind == "grid_paths":
        return (
            f"The value from {signature} is {ir['result_expression']}. Reduce seed "
            f"modulo {ir['normalization_modulus']}, use a {ir['rows']}-by-"
            f"{ir['columns']} grid, mark each non-end (r,c) blocked exactly if "
            f"{ir['blocked_expression']} == 0, and count routes from the open start "
            f"to the open end with moves restricted to {ir['moves']}.")
    if kind == "interval_union":
        return (
            f"The value from {signature} is {ir['result_expression']}. Reduce seed "
            f"modulo {ir['normalization_modulus']}; form {ir['interval_count']} "
            f"half-open intervals where start = {ir['start_expression']} and length "
            f"= {ir['length_expression']}; order them by start using insertion sort "
            "and union overlapping intervals.")
    raise ValueError(f"unsupported paraphrase semantic kind: {kind!r}")
