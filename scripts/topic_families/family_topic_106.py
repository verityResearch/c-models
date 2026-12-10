"""Bounded LRU-cache state audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Data Structures: bounded LRU cache audit"
_OPS = (
    "pivot", "push", "clip", "merge", "trace", "rank",
    "window", "sift", "fold", "gate", "span", "mask",
)
_SEEDS = [23, 70, 141, 269, 421]


def family_topic_106(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded LRU-cache audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="lru",
        domain="LRU cache state", ops=_OPS, seeds=_SEEDS,
        base_mod=109, mod_span=53, len_base=8, len_span=7,
    )
