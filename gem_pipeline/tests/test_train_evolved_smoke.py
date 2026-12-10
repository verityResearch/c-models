import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_train_evolved_weights_imports_without_crash():
    """Regression: train_evolved_weights.py must be importable.

    It loaded both factory converters at MODULE scope (top-level
    ``load_module(...)`` calls) with the wrong sys.path, so a bare
    ``import train_evolved_weights`` -- and thus the documented final-stage
    entry point that builds evolved_weights.pt -- crashed before ``main()``
    with ``ModuleNotFoundError: No module named 'src'``. The converter loads
    must be deferred into ``main()`` so importing the module is side-effect
    free and the script reaches its checkpoint-missing guard.
    """
    # Fresh import so a previously-cached module can't mask the regression.
    sys.modules.pop("train_evolved_weights", None)
    import train_evolved_weights  # noqa: F401  -- must not raise

    assert hasattr(train_evolved_weights, "main")
    # The dual-src converter loaders must exist as the deferred-load seam.
    assert hasattr(train_evolved_weights, "_load_c_converter")
    assert hasattr(train_evolved_weights, "_load_english_converter")
