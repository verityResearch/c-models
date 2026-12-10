"""Mutation buggy-pairs must carry a defect-derived, SYMBOL-FREE fix rationale as their
<thought> target -- never the private operator name (the old "Bug injected via _mutate_<fn>"
placeholder both taught vacuous reasoning and leaked an implementation symbol into the SFT CoT).
"""
from src.generation.mutation import MutationEngine

_QUAD = {
    "topic": "Arrays",
    "instruction": "Sum an int array.",
    "reasoning": "original reasoning",
    "code": (
        "#include <stdlib.h>\n"
        "int sum(const int *a, int n){ int s=0; for(int i=0;i<n;i++){ int *p=malloc(4);"
        " if(p==NULL) return -1; *p=a[i]; s+=*p; free(p); } return s; }\n"
    ),
    "testbench": "int main(void){return 0;}",
}


def test_buggy_reasoning_is_symbol_free_for_every_operator():
    eng = MutationEngine()
    for fn in list(eng.mutations):
        eng.mutations = [fn]                      # force random.choice onto this operator
        pair = eng.generate_buggy_pair(dict(_QUAD))
        if not pair.get("is_buggy"):
            continue                              # operator found no target in this fixture
        reasoning = pair["reasoning"]
        assert "_mutate" not in reasoning, f"{fn.__name__} leaked an internal symbol: {reasoning!r}"
        assert "Bug injected via" not in reasoning
        # still substantive enough to clear the reasoning pre-filter (>=6 words / >=30 chars)
        assert len(reasoning) >= 30 and len(reasoning.split()) >= 6


def test_every_operator_has_a_mapped_rationale():
    eng = MutationEngine()
    for fn in eng.mutations:
        assert fn.__name__ in MutationEngine._FIX_REASONS
        assert "_mutate" not in MutationEngine._FIX_REASONS[fn.__name__]
