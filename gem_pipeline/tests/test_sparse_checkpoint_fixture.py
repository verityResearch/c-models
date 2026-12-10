"""Optional sparse-load diagnostics must not hide unrelated warnings."""

import warnings

import pytest

from _sparse_checkpoint_fixture import (
    SPARSE_LOAD_DIAGNOSTIC,
    sparse_checkpoint_load_warning,
)


@pytest.mark.parametrize("emit_diagnostic", [False, True])
def test_sparse_load_diagnostic_is_optional_and_does_not_escape(emit_diagnostic):
    # Torch 2.12 does not emit this diagnostic; Torch 2.14 emits it for every
    # weights-only load with sparse tensors, independently of the global flag.
    with warnings.catch_warnings(record=True) as escaped:
        warnings.simplefilter("error")
        with sparse_checkpoint_load_warning():
            if emit_diagnostic:
                warnings.warn(SPARSE_LOAD_DIAGNOSTIC, UserWarning)
    assert escaped == []


@pytest.mark.parametrize("message, category", [
    ("unrelated load warning", UserWarning),
    (SPARSE_LOAD_DIAGNOSTIC + " Extra diagnostic.", UserWarning),
    (SPARSE_LOAD_DIAGNOSTIC, RuntimeWarning),
])
def test_sparse_load_unexpected_warning_fails_without_warnings_as_errors(
        message, category):
    before = list(warnings.filters)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with pytest.raises(AssertionError, match="unexpected sparse-load warning"):
            with sparse_checkpoint_load_warning():
                warnings.warn(message, category)
    assert warnings.filters == before


@pytest.mark.parametrize("raise_body", [False, True])
def test_sparse_load_context_restores_warning_filters(raise_body):
    before = list(warnings.filters)
    error = RuntimeError("load rejected fixture")
    try:
        with sparse_checkpoint_load_warning():
            warnings.warn(SPARSE_LOAD_DIAGNOSTIC, UserWarning)
            if raise_body:
                raise error
    except RuntimeError as caught:
        assert raise_body
        assert caught is error
    assert warnings.filters == before
