"""Bounded histogram-bucket numeric audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Numeric Algorithms: bounded histogram bucket audit"
_OPS = (
    "fold", "window", "rank", "sift", "clip", "trace",
    "push", "mask", "gate", "merge", "span", "pivot",
)
_SEEDS = [19, 58, 117, 214, 337]


def family_topic_104(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded histogram-bucket audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="hb",
        domain="histogram bucket scan", ops=_OPS, seeds=_SEEDS,
        base_mod=103, mod_span=49, len_base=8, len_span=6,
    )
