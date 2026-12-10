"""Bounded B-tree node audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Data Structures: bounded B-tree node audit"
_OPS = (
    "rank", "sift", "merge", "window", "gate", "pivot",
    "push", "trace", "clip", "mask", "span", "fold",
)
_SEEDS = [29, 88, 177, 341, 541]


def family_topic_109(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded B-tree node audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="bt",
        domain="B-tree node search", ops=_OPS, seeds=_SEEDS,
        base_mod=131, mod_span=59, len_base=9, len_span=6,
    )
