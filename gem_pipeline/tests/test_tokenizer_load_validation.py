"""load() must validate both tokenizer special-token schemas."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # gem_pipeline/
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizer import (
    LEGACY_SPECIAL_TOKENS,
    ReasoningTokenizer,
    SPECIAL_TOKENS,
    THINK_ALIAS_TOKENS,
)

CORPUS = [
    "int add(int a, int b) { return a + b; }",
    "<thought>premise; therefore conclusion</thought>The answer is 4.",
]


def _trained_backend(special_tokens):
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        CORPUS,
        trainer=trainers.BpeTrainer(
            vocab_size=512,
            special_tokens=list(special_tokens),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return tokenizer


def test_gem_trained_tokenizer_loads():
    """A freshly trained gem tokenizer satisfies the contract and loads."""
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
        path = os.path.join(tmp, "tokenizer.json")
        tok.save(path)
        loaded = ReasoningTokenizer.load(path)
        for expected, t in enumerate(SPECIAL_TOKENS):
            assert loaded._tk.token_to_id(t) == expected


def test_wrong_special_id_rejected():
    """A tokenizer.json whose special token sits at the wrong id is rejected."""
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
        path = os.path.join(tmp, "tokenizer.json")
        tok.save(path)
        # Corrupt the saved json: relabel the token currently at id 0 (<pad>)
        # to a non-special string so <pad> no longer maps to 0.
        with open(path) as fh:
            doc = json.load(fh)
        for entry in doc["added_tokens"]:
            if entry["id"] == 0:
                entry["content"] = "<not_pad>"
        # Mirror the rename in the BPE vocab so the file stays internally valid.
        vocab = doc["model"]["vocab"]
        if "<pad>" in vocab:
            vocab["<not_pad>"] = vocab.pop("<pad>")
        with open(path, "w") as fh:
            json.dump(doc, fh)
        with pytest.raises(ValueError, match="not gem_pipeline-trained"):
            ReasoningTokenizer.load(path)


@pytest.mark.parametrize("loader", ("path", "bytes"))
def test_malformed_json_raises_stable_value_error(tmp_path, loader):
    payload = b"{bad"
    with pytest.raises(ValueError, match="not valid tokenizer JSON"):
        if loader == "path":
            path = tmp_path / "malformed.json"
            path.write_bytes(payload)
            ReasoningTokenizer.load(path)
        else:
            ReasoningTokenizer.from_bytes(
                payload, source="malformed tokenizer fixture")


def test_legacy_five_special_tokenizer_loads_from_path_and_bytes():
    backend = _trained_backend(LEGACY_SPECIAL_TOKENS)
    payload = backend.to_str().encode("utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "legacy-tokenizer.json")
        with open(path, "wb") as handle:
            handle.write(payload)
        loaded_path = ReasoningTokenizer.load(path)

    loaded_bytes = ReasoningTokenizer.from_bytes(
        payload, source="legacy-five-special fixture")
    for tokenizer in (loaded_path, loaded_bytes):
        assert tokenizer.vocab_size == backend.get_vocab_size()
        assert tokenizer._tk.token_to_id("<think>") is None
        assert tokenizer._tk.token_to_id("</think>") is None
        assert tokenizer.decode(tokenizer.encode("<think>proof</think>")) == (
            "<think>proof</think>"
        )
        assert tokenizer.encode("<think>proof</think>") != tokenizer.encode(
            "<thought>proof</thought>"
        )


@pytest.mark.parametrize(
    "aliases",
    [
        ("<think>",),
        ("</think>", "<think>"),
    ],
)
def test_partial_or_reordered_think_alias_schema_is_rejected(aliases):
    backend = _trained_backend((*LEGACY_SPECIAL_TOKENS, *aliases))
    with pytest.raises(ValueError, match="think alias token contract"):
        ReasoningTokenizer.from_bytes(
            backend.to_str().encode("utf-8"),
            source="malformed think alias fixture",
        )


def test_new_schema_appends_aliases_without_moving_legacy_special_ids():
    tokenizer = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
    for expected, token in enumerate(LEGACY_SPECIAL_TOKENS):
        assert tokenizer._tk.token_to_id(token) == expected
    for expected, token in enumerate(
        THINK_ALIAS_TOKENS, start=len(LEGACY_SPECIAL_TOKENS)
    ):
        assert tokenizer._tk.token_to_id(token) == expected


@pytest.mark.parametrize(
    "field", ("single_word", "lstrip", "rstrip", "normalized"))
@pytest.mark.parametrize("loader", ("path", "bytes"))
def test_alias_added_token_flags_must_preserve_atomic_gguf_parity(
        tmp_path, field, loader):
    tokenizer = ReasoningTokenizer.train(iter(CORPUS), vocab_size=512)
    document = json.loads(tokenizer._tk.to_str())
    alias = next(
        entry for entry in document["added_tokens"]
        if entry["content"] == "<think>"
    )
    alias[field] = True
    payload = json.dumps(document).encode("utf-8")

    with pytest.raises(ValueError, match="exact atomic AddedToken"):
        if loader == "path":
            path = tmp_path / f"bad-{field}.json"
            path.write_bytes(payload)
            ReasoningTokenizer.load(path)
        else:
            ReasoningTokenizer.from_bytes(
                payload, source=f"bad {field} alias fixture")
