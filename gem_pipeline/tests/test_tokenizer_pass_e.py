"""Per sp T09:40Z 57th-pass Pass E findings on tokenizer.py (7th baseline; iter-2;
generation infrastructure). Substrate-class taxonomy validated at 2nd gen-infra
substrate via this audit: 2 CRITICAL + 5 HIGH + 3 MED = 10 findings match MED-HIGH
prediction. All 10 closed at this commit."""
import os, sys, tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer import ReasoningTokenizer


class TestTokenizerPassEBoundaryValidation:
    """Pass E entry-validation per sp 57th-pass 5-pass deep audit."""

    def test_c1_init_rejects_non_tokenizer_pass_e(self):
        """C1 CRITICAL Tier 1a: __init__ must reject non-Tokenizer types."""
        for bad in [None, "string", 42, {"dict": "val"}, [1, 2, 3]]:
            with pytest.raises(TypeError, match="Tokenizer instance") as exc:
                ReasoningTokenizer(bad)
            assert "Pass E" in str(exc.value)

    def test_c2_decode_rejects_none_and_non_list_ids_pass_e(self):
        """C2 CRITICAL Tier 1a: decode must reject None / non-list ids."""
        tk = self._build_real_tokenizer()
        for bad in [None, "string", 42, {"dict": "val"}]:
            with pytest.raises(ValueError, match="list/tuple of ints") as exc:
                tk.decode(bad)
            assert "Pass E" in str(exc.value)

    def test_c2_decode_rejects_non_int_elements_pass_e(self):
        """C2 CRITICAL: decode must reject non-int elements + bool gotcha."""
        tk = self._build_real_tokenizer()
        for bad in [["a", "b"], [None], [True, False], [1.5]]:
            with pytest.raises(ValueError) as exc:
                tk.decode(bad)
            assert "Pass E" in str(exc.value)

    def test_m3_decode_rejects_out_of_range_ids_pass_e(self):
        """M3 MED Tier 2: decode must reject token IDs out of [0, vocab_size)."""
        tk = self._build_real_tokenizer()
        vsize = tk.vocab_size
        with pytest.raises(ValueError, match="out of range"):
            tk.decode([vsize])  # one past end
        with pytest.raises(ValueError, match="out of range"):
            tk.decode([-1])

    def test_h1_train_rejects_none_corpus_pass_e(self):
        """H1 HIGH Tier 1a: train must reject None corpus."""
        with pytest.raises(ValueError, match="corpus must be") as exc:
            ReasoningTokenizer.train(None, vocab_size=256)
        assert "Pass E" in str(exc.value)

    def test_h2_train_rejects_invalid_vocab_size_pass_e(self):
        """H2 HIGH Tier 1a+2: train must reject non-int + non-positive vocab_size."""
        # Bool gotcha
        with pytest.raises(TypeError, match="vocab_size must be int") as exc:
            ReasoningTokenizer.train(["x"], vocab_size=True)
        assert "bool" in str(exc.value)
        # Non-int
        with pytest.raises(TypeError, match="vocab_size must be int"):
            ReasoningTokenizer.train(["x"], vocab_size=4096.5)
        # Non-positive
        with pytest.raises(ValueError, match=">= 1") as exc:
            ReasoningTokenizer.train(["x"], vocab_size=0)
        assert "Pass E" in str(exc.value)

    def test_h3_load_rejects_none_path_pass_e(self):
        """H3 HIGH Tier 1a: load must reject None path (would `str(None)='None'`)."""
        for bad in [None, 42, {"dict": "v"}, [1, 2]]:
            with pytest.raises(ValueError, match="path must be") as exc:
                ReasoningTokenizer.load(bad)
            assert "Pass E" in str(exc.value)

    def test_h4_save_rejects_none_path_pass_e(self):
        """H4 HIGH Tier 1a: save must reject None path."""
        tk = self._build_real_tokenizer()
        for bad in [None, 42, {"dict": "v"}]:
            with pytest.raises(ValueError, match="path must be") as exc:
                tk.save(bad)
            assert "Pass E" in str(exc.value)

    def test_h5_encode_rejects_non_str_text_pass_e(self):
        """H5 HIGH Tier 1a: encode must reject non-str text."""
        tk = self._build_real_tokenizer()
        for bad in [None, 42, {"dict": "v"}, [1, 2, 3]]:
            with pytest.raises(TypeError, match="text must be str") as exc:
                tk.encode(bad)
            assert "Pass E" in str(exc.value)

    def test_m1_encode_rejects_non_bool_add_special_pass_e(self):
        """M1 MED Tier 1a: encode add_special must be bool (bool ⊂ int gotcha)."""
        tk = self._build_real_tokenizer()
        for bad in [0, 1, "True", None, 1.0]:
            with pytest.raises(TypeError, match="add_special must be bool") as exc:
                tk.encode("hello", add_special=bad)
            assert "Pass E" in str(exc.value)

    def test_m2_special_token_id_rejects_non_str_name_pass_e(self):
        """M2 MED Tier 1a: _special_token_id must reject non-str name."""
        tk = self._build_real_tokenizer()
        for bad in [None, 42, {"dict": "v"}]:
            with pytest.raises(TypeError, match="name must be str") as exc:
                tk._special_token_id(bad)
            assert "Pass E" in str(exc.value)

    def _build_real_tokenizer(self):
        """Build a small real tokenizer for tests that need a working instance."""
        return ReasoningTokenizer.train(["hello world", "test string"], vocab_size=512)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
