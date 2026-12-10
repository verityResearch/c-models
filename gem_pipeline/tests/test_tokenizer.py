import os, sys, tempfile
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # gem_pipeline/
from tokenizer import ReasoningTokenizer, SPECIAL_TOKENS

CORPUS = [
    "int add(int a, int b) { return a + b; }",
    "<thought>premise; therefore conclusion</thought>The answer is 4.",
    "Unicode: café — naïve façade ☃",
]

def _train(tmp):
    tok = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
    path = os.path.join(tmp, "tokenizer.json")
    tok.save(path)
    return ReasoningTokenizer.load(path)

def test_roundtrip_exact():
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        for s in CORPUS + ["arbitrary bytes \x00\x01\xff end", ""]:
            assert tok.decode(tok.encode(s)) == s, repr(s)


def test_save_and_load_accept_pathlike():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tokenizer.json"
        trained = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
        trained.save(path)
        loaded = ReasoningTokenizer.load(path)
        assert loaded.decode(loaded.encode(CORPUS[0])) == CORPUS[0]


def test_decode_filters_control_tokens_preserves_user_defined():
    """Per sp T03:28Z 20th-pass NEW CRITICAL: decode must match c-strict GGUF
    decoder behavior — CONTROL tokens (pad/bos/eos) SUPPRESSED, USER_DEFINED
    tokens (<thought>/</thought>) PRESERVED. Pre-fix: skip_special_tokens=False
    leaked <eos> as literal string; if changed to =True, would also drop
    <thought>/</thought> (collateral USER_DEFINED loss). Explicit-control-
    filter approach matches c-strict's CONTROL-only behavior.

    Catches the Python↔c-strict semantic-equivalence gap at the token-decode
    contract layer — Phase 4 A/B measurements (gated on c-strict MED) would
    have included this asymmetry as confound rather than signal.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        body_ids = tok.encode("answer: 42", add_special=False)
        thought_open = tok._tk.token_to_id("<thought>")
        thought_close = tok._tk.token_to_id("</thought>")
        # Sequence: <bos> <thought> body </thought> body <eos>
        # Expected decode: USER_DEFINED preserved + CONTROL suppressed
        ids = [tok.bos_id, thought_open] + body_ids + [thought_close] + body_ids + [tok.eos_id]
        decoded = tok.decode(ids)
        assert "<bos>" not in decoded, (
            "CONTROL token <bos> must be suppressed (matches c-strict default)")
        assert "<eos>" not in decoded, (
            "CONTROL token <eos> must be suppressed (matches c-strict default)")
        assert "<pad>" not in decoded, (
            "CONTROL token <pad> must be suppressed (matches c-strict default)")
        assert "<thought>" in decoded, (
            "USER_DEFINED token <thought> MUST be preserved "
            "(skip_special_tokens=True would have dropped it; explicit-control-"
            "filter preserves USER_DEFINED)")
        assert "</thought>" in decoded, (
            "USER_DEFINED token </thought> MUST be preserved (same as <thought>)")


def test_decode_preserves_native_think_alias_tokens():
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        body_ids = tok.encode("reason", add_special=False)
        think_open = tok._tk.token_to_id("<think>")
        think_close = tok._tk.token_to_id("</think>")

        assert think_open == 5
        assert think_close == 6
        assert tok.decode([think_open, *body_ids, think_close]) == (
            "<think>reason</think>"
        )


def test_decode_drops_control_tokens_from_arbitrary_position():
    """Defensive: control tokens at arbitrary positions in the token sequence
    are filtered (not just from boundaries). Catches a future regression where
    control-token-filtering becomes boundary-only via index slicing."""
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        body_ids = tok.encode("hello", add_special=False)
        # Interleave control tokens: hello <eos> hello <pad> hello
        ids = body_ids + [tok.eos_id] + body_ids + [tok.pad_id] + body_ids
        decoded = tok.decode(ids)
        assert "<eos>" not in decoded
        assert "<pad>" not in decoded
        # Should be "hellohellohello" (3 hellos concatenated)
        assert decoded == "hello" * 3


def test_special_token_ids():
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        assert tok.pad_id == 0
        for t in SPECIAL_TOKENS:
            assert isinstance(tok._tk.token_to_id(t), int)
        assert tok.bos_id != tok.eos_id

def test_add_special_wraps_with_bos_eos():
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        ids = tok.encode("hello", add_special=True)
        assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id


def test_encode_batch_matches_scalar_encoding_exactly():
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        texts = [
            "",
            "Unicode: café — naïve façade ☃",
            "<thought>premise</thought><citation>ISO C11</citation>",
            "literal <pad> and embedded \x00 byte",
        ]
        assert tok.encode_batch(texts) == [tok.encode(text) for text in texts]
        assert tok.encode_batch(texts, add_special=True) == [
            tok.encode(text, add_special=True) for text in texts
        ]


def test_encode_batch_rejects_bare_or_malformed_inputs():
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        for bare in ("not a batch", b"not a batch"):
            with pytest.raises(TypeError, match="not a bare"):
                tok.encode_batch(bare)
        with pytest.raises(TypeError, match=r"texts\[1\] must be str"):
            tok.encode_batch(["ok", 3])
        with pytest.raises(TypeError, match="add_special must be bool"):
            tok.encode_batch(["ok"], add_special=1)


def test_decode_filters_none_safely_when_special_token_missing():
    """Per sp T05:15Z 31st-pass: tokenizers `token_to_id()` returns Optional[int]
    (None if the token is missing on a corrupted/externally-modified tokenizer).
    The decode None-filter comprehension drops a missing token's None before
    building control_ids.

    HONEST SCOPE (codex T05:23Z): a None in control_ids would actually be HARMLESS
    for decode's filtering -- `i not in control_ids` tests INT ids and None never
    equals an int, so valid IDs are still filtered correctly either way. So the
    None-filter is DEFENSIVE/cleanliness (a clean int-only set, robust to any
    future code that iterates control_ids), NOT a fix for mis-filtered valid IDs.
    What THIS test actually proves: decode stays correct when a special token is
    missing -- bos/eos still filtered, the missing-pad filter a no-op (correct
    degraded behavior), no crash. (The load-bearing fix is the property-side
    ValueError, pinned in test_special_token_property_raises_actionable_error.)"""
    import unittest.mock as _mock
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        orig_token_to_id = tok._tk.token_to_id
        body_ids = tok._tk.encode("hello").ids
        ids = [orig_token_to_id("<bos>")] + body_ids + [orig_token_to_id("<eos>")]
        # Simulate corrupted tokenizer where <pad> is missing (returns None)
        def fake_missing_pad(name):
            if name == "<pad>":
                return None
            return orig_token_to_id(name)
        with _mock.patch.object(tok._tk, "token_to_id", side_effect=fake_missing_pad):
            corrupted = ReasoningTokenizer(tok._tk)
        decoded = corrupted.decode(ids)
        # bos/eos still filtered (their IDs were valid via the underlying tokenizer);
        # pad missing-filter is no-op (correct degraded behavior, not set-corruption)
        assert "<bos>" not in decoded
        assert "<eos>" not in decoded


def test_decode_reuses_cached_control_ids():
    """decode should not pay token_to_id lookups on every call."""
    import unittest.mock as _mock
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        ids = [tok.bos_id] + tok.encode("hello", add_special=False) + [tok.eos_id]
        with _mock.patch.object(tok._tk, "token_to_id",
                                side_effect=AssertionError("unexpected lookup")):
            assert tok.decode(ids) == "hello"


def test_decode_and_vocab_size_reuse_cached_backend_size():
    """Repeated decode/property calls must not re-query the Rust backend."""
    import pytest
    import unittest.mock as _mock
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        ids = tok.encode("hello", add_special=True)
        cached_size = tok.vocab_size
        with _mock.patch.object(
            tok._tk,
            "get_vocab_size",
            side_effect=AssertionError("unexpected vocabulary-size query"),
        ):
            assert tok.vocab_size == cached_size
            assert tok.decode(ids) == "hello"
            assert tok.decode(ids) == "hello"
            with pytest.raises(ValueError, match=rf"\[0, {cached_size}\)"):
                tok.decode([cached_size])


def test_constructor_detaches_cached_vocabulary_from_caller_backend():
    with tempfile.TemporaryDirectory() as tmp:
        trained = _train(tmp)
        caller_backend = Tokenizer.from_str(trained._tk.to_str())
        wrapped = ReasoningTokenizer(caller_backend)
        original_size = wrapped.vocab_size

        assert caller_backend.add_tokens(["<caller-added-token>"]) == 1
        assert caller_backend.get_vocab_size() == original_size + 1
        assert wrapped._tk.token_to_id("<caller-added-token>") is None
        assert wrapped.vocab_size == original_size
        ids = wrapped.encode("<caller-added-token>")
        assert ids and max(ids) < original_size
        assert wrapped.decode(ids) == "<caller-added-token>"
        assert wrapped.encode_batch(["<caller-added-token>"]) == [ids]


def test_compatibility_backend_cannot_mutate_operational_vocabulary():
    """Historical ``_tk`` access may inspect, but never grow, vocabulary."""
    import pytest
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        original_size = tok.vocab_size
        original_ids = tok.encode("<view-added-token>")

        with pytest.raises(AttributeError, match="add_tokens"):
            tok._tk.add_tokens(["<view-added-token>"])
        with pytest.raises(AttributeError, match="add_special_tokens"):
            tok._tk.add_special_tokens(["<view-special-token>"])
        with pytest.raises(AttributeError, match="train_from_iterator"):
            tok._tk.train_from_iterator(["new vocabulary"])
        with pytest.raises(AttributeError, match="has no setter"):
            tok._tk = Tokenizer.from_str(tok._tk.to_str())

        assert tok.vocab_size == original_size == tok._tk.get_vocab_size()
        assert tok.encode("<view-added-token>") == original_ids
        assert tok.encode_batch(["<view-added-token>"]) == [original_ids]
        assert tok.decode(original_ids) == "<view-added-token>"


def test_cached_vocab_decode_is_exhaustively_exact_after_save_load():
    """Caching preserves legacy decode semantics for every persisted token ID."""
    with tempfile.TemporaryDirectory() as tmp:
        trained = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
        path = os.path.join(tmp, "tokenizer.json")
        trained.save(path)
        loaded = ReasoningTokenizer.load(path)

        for tok in (trained, loaded):
            backend_size = tok._tk.get_vocab_size()
            assert tok.vocab_size == backend_size
            control_ids = {
                tok._tk.token_to_id("<pad>"),
                tok._tk.token_to_id("<bos>"),
                tok._tk.token_to_id("<eos>"),
            }
            for token_id in range(backend_size):
                expected_ids = [] if token_id in control_ids else [token_id]
                expected = tok._tk.decode(
                    expected_ids, skip_special_tokens=False)
                assert tok.decode([token_id]) == expected

            all_ids = list(range(backend_size))
            expected = tok._tk.decode(
                [token_id for token_id in all_ids if token_id not in control_ids],
                skip_special_tokens=False,
            )
            assert tok.decode(all_ids) == expected

        assert loaded.vocab_size == trained.vocab_size


def test_decode_accepts_index_compatible_ids():
    """Model/NumPy-style scalar ids should decode if they implement __index__."""
    class IndexLike:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        ids = [IndexLike(i) for i in tok.encode("hello", add_special=True)]
        assert tok.decode(ids) == "hello"


def test_train_warns_when_vocab_below_byte_floor():
    import pytest
    floor = len(SPECIAL_TOKENS) + 256
    with pytest.warns(UserWarning, match="below the byte-level floor"):
        tok = ReasoningTokenizer.train(CORPUS, vocab_size=16)
    assert tok.vocab_size >= floor
    assert tok.decode(tok.encode("byte-safe \x00\xff")) == "byte-safe \x00\xff"


def test_special_token_property_raises_actionable_error_when_missing():
    """Per sp T05:15Z 31st-pass: pad_id/bos_id/eos_id properties returned
    Optional[int] (could be None) despite `-> int` type annotation. Pre-fix
    a corrupted tokenizer would silently propagate None to callers expecting
    int — `[bos_id] + ids + [eos_id]` at encode would insert None producing
    opaque downstream failures; comparisons `id == eos_id` could silently
    miss valid IDs.

    Post-fix: _special_token_id helper raises actionable ValueError naming
    the missing token + remediation path."""
    import pytest
    import unittest.mock as _mock
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        orig_token_to_id = tok._tk.token_to_id
        def fake_missing_eos(name):
            if name == "<eos>":
                return None
            return orig_token_to_id(name)
        with _mock.patch.object(tok._tk, "token_to_id", side_effect=fake_missing_eos):
            with pytest.raises(ValueError, match=r"special token '<eos>' missing"):
                _ = tok.eos_id
            # Sound tokens still work
            assert isinstance(tok.bos_id, int)
            assert isinstance(tok.pad_id, int)


def test_special_token_properties_byte_unchanged_on_sound_tokenizer():
    """Defensive: on a sound tokenizer (all special tokens present), the
    pad_id / bos_id / eos_id properties return the same int they did pre-fix.
    Back-compat byte-identity check."""
    with tempfile.TemporaryDirectory() as tmp:
        tok = _train(tmp)
        expected_pad = tok._tk.token_to_id("<pad>")
        expected_bos = tok._tk.token_to_id("<bos>")
        expected_eos = tok._tk.token_to_id("<eos>")
        assert tok.pad_id == expected_pad
        assert tok.bos_id == expected_bos
        assert tok.eos_id == expected_eos
        for prop in (tok.pad_id, tok.bos_id, tok.eos_id):
            assert isinstance(prop, int)


def test_train_rejects_bare_string_corpus():
    # codex 10-pass residual: a bare str/bytes corpus is iterable -> trains over individual CHARACTERS instead
    # of strings (a likely caller mistake -- the bare-string-container class). Require a non-str iterable.
    import pytest
    for bad in ["hello world", b"bytes"]:
        with pytest.raises(ValueError, match="not a bare"):
            ReasoningTokenizer.train(bad, vocab_size=512)


def test_train_rejects_non_string_corpus_elements():
    # codex MED-HIGH: each corpus ELEMENT must be a string (not just the container) -- a non-str element would
    # reach BpeTrainer as an obscure failure. Validated lazily (streaming-safe) as it's consumed.
    import pytest
    with pytest.raises(TypeError, match="corpus element"):
        ReasoningTokenizer.train(["ok", 123, "more"], vocab_size=512)


def test_load_save_accept_bytes_path():
    # codex MED: load/save allowed bytes paths but str(bytes) mangles to the repr "b'...'" -> wrong file.
    # os.fsdecode decodes a bytes path correctly; round-trip through a bytes path lands on the right file.
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(CORPUS, vocab_size=512)
        bpath = os.path.join(tmp, "tok.json").encode()              # bytes path
        tok.save(bpath)
        assert os.path.exists(os.fsdecode(bpath))                   # saved to the CORRECT file, not "b'...'"
        reloaded = ReasoningTokenizer.load(bpath)
        assert reloaded.decode(reloaded.encode("hi")) == "hi"
