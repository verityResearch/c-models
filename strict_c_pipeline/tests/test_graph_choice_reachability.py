# Nullable graph choices retain every non-null reachability alternative.
import pytest
from src.verification import forced_edge_graph as graph
from src.verification import forced_edge_state as state

KIND = "ptr:record:N"


@pytest.mark.parametrize("nested", [False, True])
def test_nullable_choice_reaches_each_nonnull_tail_alternative(nested):
    proof = object.__new__(graph.GraphProof)
    pointer = graph.ChoiceRef(KIND, (None, 1))
    record = state.Record("record:N", (("next", pointer),))
    heap = graph.Heap((record, state.Record("record:N", ())), ("site:0", "site:0"))
    value = record if nested else pointer
    assert proof._reaches_tail(value, heap, 1, set())


def test_nullable_choice_prevents_reachable_tail_truncation():
    proof = object.__new__(graph.GraphProof)
    record = state.Record("record:N", ())
    short = graph.Heap((record,), ("site:0",))
    long = graph.Heap((record, record), ("site:0", "site:0"))
    states = [{graph.HEAP: short, "p": graph.Ref(KIND, None)},
              {graph.HEAP: long, "p": graph.ChoiceRef(KIND, (None, 1))}]
    with pytest.raises(state.Unsupported, match="incompatible allocation histories"):
        proof._join_allocation_histories([short, long], states)


def test_unreachable_common_site_tail_can_be_truncated():
    """A nonempty, object-preserving common allocation tail is safe to drop."""
    proof = object.__new__(graph.GraphProof)
    record = state.Record("record:N", ())
    short = graph.Heap((record,), ("site:0",))
    long = graph.Heap((record, record), ("site:0", "site:1"))
    states = [{graph.HEAP: short, "p": graph.Ref(KIND, 0)},
              {graph.HEAP: long, "p": graph.Ref(KIND, 0)}]
    heaps, joined = proof._join_allocation_histories([short, long], states)
    assert [len(heap.objects) for heap in heaps] == [1, 1]
    assert all(len(env[graph.HEAP].objects) == 1 for env in joined)


def test_nullable_choice_with_only_prefix_targets_does_not_reach_tail():
    proof = object.__new__(graph.GraphProof)
    record = state.Record("record:N", ())
    heap = graph.Heap((record, record), ("site:0", "site:0"))
    assert not proof._reaches_tail(graph.ChoiceRef(KIND, (None, 0)), heap, 1, set())
