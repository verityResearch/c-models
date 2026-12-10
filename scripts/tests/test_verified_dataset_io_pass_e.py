"""Per sp T10:10Z 60th-pass Pass E findings on scripts/verified_dataset_io.py
(gen-infrastructure; 4th anchor in substrate-class taxonomy validation).
Substrate-class taxonomy now PRODUCTION-READY at 4-ANCHOR scale.

This audit closes: C1 CRITICAL samples-iterability + H1 path-type + H2 source-type +
H3 bool-params. M1-M3 deferred per #20c diminishing-returns boundary mobility."""
import os, sys, tempfile, json
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verified_dataset_io import (
    unwrap_verified_payload,
    load_verified_dataset,
    write_verified_dataset,
)


class TestVerifiedDatasetIOPassEBoundaryValidation:
    """Pass E entry-validation per sp 60th-pass 5-pass deep audit."""

    def test_c1_write_rejects_non_iterable_samples_pass_e(self):
        """C1 CRITICAL Tier 1a: write_verified_dataset must reject non-iterable
        samples with contract-violation message (was generic TypeError from list())."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.json")
            for bad in [None, 42, 3.14]:
                with pytest.raises(TypeError, match="samples must be iterable") as exc:
                    write_verified_dataset(path, bad)
                assert "Pass E" in str(exc.value)
                assert "C1 CRITICAL" in str(exc.value)

    def test_h1_load_rejects_non_str_path_pass_e(self):
        """H1 HIGH Tier 1a: load_verified_dataset must reject non-str/bytes/PathLike
        path at entry; pre-fix slipped to AttributeError on os.path operations."""
        for bad in [None, 42, {"dict": "v"}, [1, 2]]:
            with pytest.raises(TypeError, match="path must be") as exc:
                load_verified_dataset(bad)
            assert "Pass E" in str(exc.value)
            assert "H1" in str(exc.value)

    def test_h1_write_rejects_non_str_path_pass_e(self):
        """H1 HIGH Tier 1a: write_verified_dataset symmetric path validation."""
        for bad in [None, 42, {"dict": "v"}]:
            with pytest.raises(TypeError, match="path must be") as exc:
                write_verified_dataset(bad, [])
            assert "Pass E" in str(exc.value)
            assert "H1" in str(exc.value)

    def test_h2_unwrap_rejects_non_str_source_pass_e(self):
        """H2 HIGH Tier 1a: unwrap_verified_payload must reject non-str source —
        pre-fix would have crashed at format/concat in error-emission path."""
        for bad in [None, 42, {"dict": "v"}, [1, 2]]:
            with pytest.raises(TypeError, match="source must be str") as exc:
                unwrap_verified_payload([], source=bad)
            assert "Pass E" in str(exc.value)
            assert "H2" in str(exc.value)

    def test_h3_load_rejects_non_bool_missing_ok_pass_e(self):
        """H3 HIGH Tier 1a: missing_ok must be bool (consistent with schema_version's
        explicit bool-rejection — was pattern-asymmetric within substrate). 
        Bool ⊂ int gotcha: truthy non-bool would silently activate short-circuit."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "nonexistent.json")
            for bad in [1, "yes", None, 0.5]:
                with pytest.raises(TypeError, match="missing_ok must be bool") as exc:
                    load_verified_dataset(path, missing_ok=bad)
                assert "Pass E" in str(exc.value)
                assert "H3" in str(exc.value)

    def test_h3_load_rejects_non_bool_empty_ok_pass_e(self):
        """H3 HIGH Tier 1a: empty_ok must be bool (symmetric with missing_ok)."""
        with tempfile.TemporaryDirectory() as d:
            # Need an existing file so missing_ok=True doesn't short-circuit
            path = os.path.join(d, "empty.json")
            with open(path, "w") as f:
                f.write("[]")
            for bad in [1, "yes", None, 0.5]:
                with pytest.raises(TypeError, match="empty_ok must be bool") as exc:
                    load_verified_dataset(path, missing_ok=True, empty_ok=bad)
                assert "Pass E" in str(exc.value)
                assert "H3" in str(exc.value)

    def test_back_compat_sound_inputs_unchanged_pass_e(self):
        """Back-compat verification: sound inputs continue to work post Pass E
        hardening. Round-trip write→load with all 4 closures active."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ds.json")
            samples = [{"quadruplet": {"x": 1}}, {"quadruplet": {"y": 2}}]
            write_verified_dataset(path, samples)  # sound: list of dicts
            loaded = load_verified_dataset(path, missing_ok=False, empty_ok=False)
            assert loaded == samples
            # Generator also works (iter-able)
            path2 = os.path.join(d, "ds2.json")
            write_verified_dataset(path2, (s for s in samples))
            loaded2 = load_verified_dataset(path2)
            assert loaded2 == samples


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
