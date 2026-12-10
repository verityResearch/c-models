# Refutation twins for nullable graph choices; execution held with the arc.
import pytest
from src.verification import forced_edge_graph as graph
from src.verification import forced_edge_state as state

KIND = "ptr:record:N"


def guard_fixture(pointer):
    functions = state.parsed_functions(
        "struct N {int v; struct N *next;};"
        "int f(struct N *p) {if(p->next != 0) return 1; return 0;}"
    )
    proof = graph.GraphProof(functions)
    condition = functions["f"].body.block_items[0].cond
    records = tuple(
        state.Record("record:N", (("v", state.bounded("int", i, i)),
                                   ("next", next_pointer)))
        for i, next_pointer in enumerate((graph.Ref(KIND, None),
                                         graph.MaybeRef(KIND, 2),
                                         graph.Ref(KIND, None)))
    )
    env = {graph.HEAP: graph.Heap(records, ("site:0", "site:1", "site:2")),
           "p": pointer}
    return proof, condition, env


@pytest.mark.parametrize("truth", [False, True])
def test_ambiguous_base_guard_preserves_unselected_object_fields(truth):
    proof, condition, env = guard_fixture(graph.ChoiceRef(KIND, (0, 1)))
    narrowed = proof.assume(condition, env, truth)
    # Only the selected object's field is constrained. Forgetting which
    # object was selected cannot justify narrowing every object's field.
    assert narrowed == env


@pytest.mark.parametrize("truth,expected", [(True, 2), (False, None)])
def test_single_base_guard_narrows_only_its_own_field(truth, expected):
    proof, condition, env = guard_fixture(graph.Ref(KIND, 1))
    narrowed = proof.assume(condition, env, truth)
    assert dict(narrowed[graph.HEAP].objects[1].fields)["next"] == graph.Ref(KIND, expected)
    assert narrowed[graph.HEAP].objects[0] == env[graph.HEAP].objects[0]
    assert narrowed[graph.HEAP].objects[2] == env[graph.HEAP].objects[2]
    assert isinstance(dict(env[graph.HEAP].objects[1].fields)["next"], graph.MaybeRef)


def test_impossible_member_guard_returns_unreachable_state_sentinel():
    proof, condition, env = guard_fixture(graph.Ref(KIND, 0))
    assert proof.assume(condition, env, True) is None
