"""Compare supplied collection assertions, never collection/source authority."""


def compare_collected_ids(
    *, full: tuple[str, ...], core: tuple[str, ...],
    shard_a: tuple[str, ...], shard_b: tuple[str, ...],
) -> dict[str, object]:
    """Require a disjoint exact partition of bounded opaque pytest node IDs.

    Does not execute pytest, authenticate source or attest collection conditions.
    Bounds: 100,000 IDs per lane, 4 KiB per ID and 64 MiB aggregate UTF-8 bytes.
    """
    lanes = {"full": full, "core": core, "shard_a": shard_a, "shard_b": shard_b}
    total = 0
    for name, nodes in lanes.items():
        if type(nodes) is not tuple or not 0 < len(nodes) <= 100_000:
            raise ValueError(f"{name}: bounded nonempty node-ID tuple required")
        for node in nodes:
            if type(node) is not str or not 0 < len(node) <= 4096:
                raise ValueError(f"{name}: bounded exact node-ID text required")
            size = len(node.encode("utf-8"))
            if size > 4096:
                raise ValueError(f"{name}: node-ID byte limit")
            total += size
            if total > 64 * 1024**2:
                raise ValueError("collection aggregate byte limit")
    sets = {name: set(nodes) for name, nodes in lanes.items()}
    for name, nodes in lanes.items():
        if len(sets[name]) != len(nodes):
            raise ValueError(f"{name}: duplicate node IDs")
    union: set[str] = set()
    for name in ("core", "shard_a", "shard_b"):
        if union.intersection(sets[name]):
            raise ValueError("collection partitions overlap")
        union.update(sets[name])
    if union != sets["full"]:
        raise ValueError("collection partition has gaps or extras")
    return {
        "counts": {name: len(nodes) for name, nodes in lanes.items()},
        "collection_observed": False,
        "source_authenticated": False,
        "execution_verified": False,
    }
