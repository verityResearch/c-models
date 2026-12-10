"""Bounded Bloom-filter bit audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Bit Manipulation: bounded Bloom-filter audit"
_OPS = (
    "mask", "trace", "pivot", "push", "window", "rank",
    "clip", "fold", "gate", "span", "merge", "sift",
)
_SEEDS = [25, 76, 153, 293, 463]


def family_topic_107(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded Bloom-filter audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="bf",
        domain="Bloom filter bitset", ops=_OPS, seeds=_SEEDS,
        base_mod=113, mod_span=55, len_base=7, len_span=8,
    )
