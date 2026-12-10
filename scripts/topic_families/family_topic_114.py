"""Bounded slab-allocator state audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Memory Management: bounded slab-allocator audit"
_OPS = (
    "clip", "merge", "push", "sift", "window", "trace",
    "rank", "gate", "span", "mask", "pivot", "fold",
)
_SEEDS = [39, 118, 237, 461, 727]


def family_topic_114(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded slab-allocator audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="sl",
        domain="slab allocator state", ops=_OPS, seeds=_SEEDS,
        base_mod=157, mod_span=69, len_base=9, len_span=7,
    )
