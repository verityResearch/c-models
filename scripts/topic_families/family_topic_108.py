"""Bounded ring-buffer state audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Data Structures: bounded ring-buffer audit"
_OPS = (
    "push", "window", "span", "clip", "merge", "pivot",
    "trace", "sift", "rank", "fold", "mask", "gate",
)
_SEEDS = [27, 82, 165, 317, 499]


def family_topic_108(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded ring-buffer audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="rb",
        domain="ring buffer state", ops=_OPS, seeds=_SEEDS,
        base_mod=127, mod_span=57, len_base=8, len_span=8,
    )
