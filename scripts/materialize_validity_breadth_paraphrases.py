#!/usr/bin/env python3
"""Materialize mechanically reviewed paraphrases for the validity matrix."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
GEM_ROOT = ROOT / "gem_pipeline"
for path in (str(ROOT), str(GEM_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from holdout_v2_builder_common import (  # noqa: E402
    publish_json_exclusive,
    read_regular_json,
)
import validity_breadth_matrix as matrix  # noqa: E402


def materialize_paraphrases(
    transfer_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the canonical 16-anchor, two-proof-lineage paraphrase set."""
    with ExitStack() as stack:
        renderers, source_binding, snapshots = \
            matrix._load_paraphrase_renderers(stack)
        anchor_ids = matrix.canonical_paraphrase_anchor_ids(transfer_rows)
        indexed: dict[str, Mapping[str, Any]] = {}
        for index, row in enumerate(transfer_rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"transfer row {index} is malformed")
            case_id = row.get("case_id")
            if isinstance(case_id, str):
                indexed[case_id] = row
        rows = []
        for anchor_id in anchor_ids:
            anchor = indexed[anchor_id]
            semantic_ir = matrix.strict_c_prompt_semantic_ir(anchor.get("prompt"))
            variants = []
            for lineage in matrix.PARAPHRASE_PROOF_LINEAGES:
                prompt = renderers[lineage](semantic_ir)
                evidence = matrix.paraphrase_equivalence_evidence(
                    anchor,
                    variant_prompt=prompt,
                    proof_lineage=lineage,
                    renderers=renderers,
                    renderer_source_binding=source_binding,
                )
                variant_id = matrix.paraphrase_variant_id(
                    anchor_id, lineage, prompt)
                variants.append({
                    "variant_id": variant_id,
                    "prompt": prompt,
                    "prompt_sha256": matrix._digest_text(prompt),
                    "proof_lineage": lineage,
                    "semantic_equivalence_evidence": evidence,
                    "semantic_equivalence_evidence_sha256":
                        matrix._holdout._canonical_sha256(evidence),
                    "model_visible_fields": ["prompt"],
                })
            rows.append({
                "case_id": matrix.paraphrase_case_id(
                    anchor_id, [item["variant_id"] for item in variants]),
                "anchor_case_id": anchor_id,
                "family": anchor["family"],
                "shared_oracle_sha256": anchor["oracle_sha256"],
                "shared_interface_sha256": anchor["interface_sha256"],
                "variants": variants,
            })
        for snapshot in snapshots:
            snapshot.assert_unchanged()
        return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    transfer, transfer_sha256 = read_regular_json(args.transfer)
    if not isinstance(transfer, list):
        raise ValueError("transfer artifact must be a JSON array")
    rows = materialize_paraphrases(transfer)
    output = publish_json_exclusive(args.output, rows)
    print({
        "output": output,
        "rows": len(rows),
        "families": len({row["family"] for row in rows}),
        "variants": sum(len(row["variants"]) for row in rows),
        "transfer_sha256": transfer_sha256,
        "profile": matrix.PARAPHRASE_PROFILE,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
