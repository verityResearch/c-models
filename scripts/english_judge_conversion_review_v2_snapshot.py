"""Owned synthetic snapshot lifecycle, not an enrolled runtime launcher."""

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path

from english_judge_conversion_review_v2_materialization import (
    populate_release_members, _verify_staged_tree,
)
from english_judge_conversion_review_v2_mount_namespace import (
    fresh_snapshot_storage, seal_snapshot_storage,
)
from validate_english_judge_conversion_review import _identity


@contextmanager
def sealed_synthetic_snapshot(
    root: str, members: tuple[tuple[str, int, str, bool], ...],
) -> Iterator[int]:
    """Hold a copied readonly root until postflight, then discard its storage.

    Disposable root worker only. Trusted callers must not launch any child
    without independent complete-descendant supervision, and must withhold
    outputs until this context exits successfully. No production caller exists.
    The yielded descriptor is borrowed: never close, replace or retain it.
    Supplied inventory is synthetic, not authenticated runtime enrollment.
    """
    with fresh_snapshot_storage() as storage:
        baseline = populate_release_members(root, members, destination=storage)
        descriptor = os.open(storage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if _identity(os.fstat(descriptor)) != baseline["."]:
                raise RuntimeError("held snapshot root differs from copy baseline")
            seal_snapshot_storage(descriptor)

            def verify() -> None:
                if not os.fstatvfs(descriptor).f_flag & os.ST_RDONLY:
                    raise RuntimeError("snapshot became writable")
                if _identity(os.fstat(descriptor)) != baseline["."]:
                    raise RuntimeError("held snapshot identity changed")
                if _verify_staged_tree(Path(storage), members, directory_mode=0o555) != baseline:
                    raise RuntimeError("sealed snapshot inventory or identity changed")

            verify()
            yield descriptor
            verify()
        finally:
            os.close(descriptor)
    # Only successful context exit establishes disposal; it grants no authority.
