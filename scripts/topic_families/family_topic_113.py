"""Bounded packet-checksum bit audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Bit Manipulation: bounded packet-checksum audit"
_OPS = (
    "trace", "mask", "fold", "window", "merge", "rank",
    "clip", "push", "sift", "gate", "pivot", "span",
)
_SEEDS = [37, 112, 225, 437, 691]


def family_topic_113(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded packet-checksum audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="pc",
        domain="packet checksum", ops=_OPS, seeds=_SEEDS,
        base_mod=151, mod_span=67, len_base=8, len_span=9,
    )
