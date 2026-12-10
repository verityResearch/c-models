"""Narrow handling of the optional diagnostic from sparse checkpoint loads."""

from contextlib import contextmanager
from typing import Iterator
import warnings


SPARSE_LOAD_DIAGNOSTIC = (
    "Validating sparse tensor invariants because weights_only=True; "
    "this is an O(nnz) scan per sparse tensor and may be slow for "
    "large checkpoints."
)


@contextmanager
def sparse_checkpoint_load_warning() -> Iterator[None]:
    """Allow only the known optional diagnostic; never alter load validation."""
    with warnings.catch_warnings(record=True) as observed:
        # Recording is not suppression: every warning is checked in finally,
        # including when the expected checkpoint-rejection exception unwinds.
        warnings.simplefilter("always")
        try:
            yield
        finally:
            for warning in observed:
                if (warning.category is not UserWarning
                        or str(warning.message) != SPARSE_LOAD_DIAGNOSTIC):
                    raise AssertionError(
                        f"unexpected sparse-load warning: {warning.message}"
                    )
