from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "scripts", ROOT / "gem_pipeline", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import materialize_validity_breadth_paraphrases as materializer
import validity_breadth_matrix as matrix


def _transfer_rows(*, families: int = 8, rows_per_family: int = 2):
    rows = []
    for family_index in range(families):
        for item in range(rows_per_family):
            index = family_index * rows_per_family + item
            signature = f"int f_{index}(int seed)"
            prompt = (
                f"Implement {signature}: reduce the seed modulo "
                f"{17 + family_index}, build a 4-item bounded fixture "
                "state, apply helpers fold, mask, span, window, and return "
                "the modular audit checksum.")
            code = f"{signature} {{ return seed + {item + 1}; }}"
            testbench = (
                f"int {signature.split(' ', 1)[1]};\n"
                f"int main(void) {{ return f_{index}(0) != {item + 1}; }}")
            rows.append({
                "case_id": f"transfer-{index:03d}",
                "family": f"family-{family_index:02d}",
                "stratum": (
                    "unseen_family" if family_index < 4
                    else "unseen_composition"),
                "prompt": prompt,
                "reference_code": code,
                "testbench": testbench,
                "oracle_sha256": f"{family_index:x}" * 64,
                "interface_sha256": matrix.strict_c_interface_sha256(
                    prompt, code, testbench),
            })
    return rows


def test_materializer_builds_balanced_structured_ir_paraphrases():
    rows = materializer.materialize_paraphrases(_transfer_rows())

    assert len(rows) == matrix.PARAPHRASE_ANCHORS
    assert len({row["family"] for row in rows}) == matrix.MIN_PARAPHRASE_FAMILIES
    anchor_index = {
        row["case_id"]: row for row in _transfer_rows()
    }
    assert {
        anchor_index[row["anchor_case_id"]]["stratum"] for row in rows
    } == {"unseen_family", "unseen_composition"}
    for row in rows:
        assert len(row["variants"]) == matrix.PARAPHRASES_PER_ANCHOR
        lineages = {variant["proof_lineage"] for variant in row["variants"]}
        assert len(lineages) == matrix.PARAPHRASES_PER_ANCHOR
        for variant in row["variants"]:
            evidence = variant["semantic_equivalence_evidence"]
            assert evidence["equivalent"] is True
            assert evidence["contract_sha256"]
            assert variant["semantic_equivalence_evidence_sha256"] == \
                matrix._holdout._canonical_sha256(evidence)


@pytest.mark.parametrize("prompt", [
    (
        "Implement int f_1(int seed): reduce the seed modulo 97, build a "
        "8-item bounded packet state, apply helpers fold, mask, span, window, "
        "and return the modular audit checksum."
    ),
    (
        "Implement int f_2(int seed): normalize seed modulo 17, build a "
        "6-vertex forward-only DAG with an edge i->j exactly when "
        "(base+3*i+5*j+2)%4 is zero, then return "
        "10*topological_layer_count + edge_count + base."
    ),
    (
        "Implement int f_3(int seed): normalize seed modulo 29, start in state "
        "base%4, generate 12 symbols (base+position*2+4)%3, update state to "
        "(state+symbol+1)%4, accumulate state*(position+1), and return "
        "checksum + base."
    ),
    (
        "Implement int f_4(int seed): normalize seed modulo 19, build a 5x5 "
        "grid whose non-end cell (r,c) is blocked when "
        "(3*r+5*c+base+1)%5 is zero, count paths from the open start to the "
        "open end using only down/right moves, and return path_count + base."
    ),
    (
        "Implement int f_5(int seed): normalize seed modulo 23, generate 7 "
        "half-open intervals with start=(base+i*3+3)%23 and "
        "length=1+(base+2*i+3)%5, insertion-sort them by start, merge "
        "overlaps, and return covered union length + base."
    ),
])
def test_independent_variant_grammars_roundtrip_every_semantic_kind(prompt):
    ir = matrix.strict_c_prompt_semantic_ir(prompt)
    with ExitStack() as stack:
        renderers, _binding, snapshots = matrix._load_paraphrase_renderers(stack)
        for lineage in matrix.PARAPHRASE_PROOF_LINEAGES:
            variant = renderers[lineage](ir)
            assert variant != prompt
            assert matrix.parse_structured_paraphrase(variant, lineage) == ir
        for snapshot in snapshots:
            snapshot.assert_unchanged()


def test_renderer_source_binding_covers_two_distinct_files():
    binding = matrix.paraphrase_renderer_source_binding()
    assert binding["profile"] == matrix.PARAPHRASE_RENDERER_SOURCE_PROFILE
    assert len(binding["files"]) == 2
    assert len(set(binding["files"].values())) == 2
    assert binding["aggregate_sha256"] == \
        matrix._holdout._canonical_sha256(binding["files"])


def test_paraphrase_proof_requires_bound_renderer_to_emit_prompt():
    anchor = _transfer_rows()[0]
    ir = matrix.strict_c_prompt_semantic_ir(anchor["prompt"])
    with ExitStack() as stack:
        held_renderers, binding, _snapshots = \
            matrix._load_paraphrase_renderers(stack)
        lineage = matrix.PARAPHRASE_PROOF_LINEAGES[0]
        prompt = held_renderers[lineage](ir)
    wrong_renderers = {
        item: (lambda _ir, value=prompt: value + " ")
        for item in matrix.PARAPHRASE_PROOF_LINEAGES
    }

    with pytest.raises(ValueError, match="bound proof renderer"):
        matrix.paraphrase_equivalence_evidence(
            anchor,
            variant_prompt=prompt,
            proof_lineage=lineage,
            renderers=wrong_renderers,
            renderer_source_binding=binding,
        )


def test_paraphrase_proof_rejects_renderer_semantic_drift():
    anchor = _transfer_rows()[0]
    ir = matrix.strict_c_prompt_semantic_ir(anchor["prompt"])
    with ExitStack() as stack:
        held_renderers, binding, _snapshots = \
            matrix._load_paraphrase_renderers(stack)
        lineage = matrix.PARAPHRASE_PROOF_LINEAGES[0]
        drifted_prompt = held_renderers[lineage](ir).replace(
            "containing 4 items", "containing 5 items", 1)
    drifted_renderers = dict(held_renderers)
    drifted_renderers[lineage] = lambda _ir: drifted_prompt

    with pytest.raises(ValueError, match="different semantic IR"):
        matrix.paraphrase_equivalence_evidence(
            anchor,
            variant_prompt=drifted_prompt,
            proof_lineage=lineage,
            renderers=drifted_renderers,
            renderer_source_binding=binding,
        )


def test_materializer_rejects_noncanonical_anchor_prompt():
    transfer = _transfer_rows()
    transfer[0]["prompt"] = "Write something vaguely similar."

    with pytest.raises(ValueError, match="canonical Implement signature"):
        materializer.materialize_paraphrases(transfer)


def test_materializer_requires_eight_two_case_families():
    with pytest.raises(ValueError, match="eight families with two anchors"):
        materializer.materialize_paraphrases(
            _transfer_rows(families=7, rows_per_family=3))
