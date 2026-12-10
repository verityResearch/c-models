"""Bounded topological-level graph audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Graph Algorithms: bounded topological level audit"
_OPS = (
    "merge", "gate", "window", "span", "rank", "push",
    "trace", "clip", "sift", "mask", "pivot", "fold",
)
_SEEDS = [21, 64, 129, 245, 389]


def family_topic_105(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded topological-level audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="tl",
        domain="topological level graph", ops=_OPS, seeds=_SEEDS,
        base_mod=107, mod_span=51, len_base=7, len_span=7,
    )
