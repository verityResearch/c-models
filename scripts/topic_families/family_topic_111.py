"""Bounded relaxation-queue graph audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Graph Algorithms: bounded relaxation-queue audit"
_OPS = (
    "merge", "push", "rank", "gate", "span", "window",
    "trace", "mask", "clip", "fold", "pivot", "sift",
)
_SEEDS = [33, 100, 201, 389, 617]


def family_topic_111(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded relaxation-queue audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="rq",
        domain="relaxation queue graph", ops=_OPS, seeds=_SEEDS,
        base_mod=139, mod_span=63, len_base=8, len_span=8,
    )
