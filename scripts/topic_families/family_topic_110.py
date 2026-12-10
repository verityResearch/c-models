"""Bounded radix-digit numeric audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Numeric Algorithms: bounded radix-digit audit"
_OPS = (
    "fold", "rank", "mask", "trace", "window", "clip",
    "push", "merge", "span", "gate", "sift", "pivot",
)
_SEEDS = [31, 94, 189, 365, 577]


def family_topic_110(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded radix-digit audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="rd",
        domain="radix digit pass", ops=_OPS, seeds=_SEEDS,
        base_mod=137, mod_span=61, len_base=7, len_span=9,
    )
