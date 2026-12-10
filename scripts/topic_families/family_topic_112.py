"""Bounded lexer-mode parser audit family."""

from ._bounded_array_family import make_bounded_array_family

_TOPIC = "Parser Logic: bounded lexer-mode audit"
_OPS = (
    "gate", "trace", "span", "mask", "rank", "clip",
    "window", "push", "pivot", "merge", "fold", "sift",
)
_SEEDS = [35, 106, 213, 413, 653]


def family_topic_112(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded lexer-mode audit."""
    return make_bounded_array_family(
        idx, complexity, topic=_TOPIC, prefix="lx",
        domain="lexer mode parser", ops=_OPS, seeds=_SEEDS,
        base_mod=149, mod_span=65, len_base=7, len_span=8,
    )
