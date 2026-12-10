"""Exact-parity coverage for batched SFT materialization."""

import os
import re
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import (  # noqa: E402
    IGNORE_INDEX,
    ReasoningModelTrainer,
    SFTBatch,
    TinyLanguageModel,
    create_doxastele_mask,
)
from tokenizer import ReasoningTokenizer  # noqa: E402


_LEGACY_AUTHORITY_REGEX = re.compile(
    "|".join((
        r"<citation>.*?</citation>",
        r"<invariant>.*?</invariant>",
        r"<acsl>.*?</acsl>",
        r"\b[A-Z]{3}\d{2}-C\b",
        r"\bISO\s+C(?:99|11|17|23)?\b",
        r"\bSEI\s+CERT\b",
        r"\bMISRA\b",
        r"\bPOSIX\b",
        r"\bNIST\s+AI\s+RMF\b",
        r"Predicate:\s*.*?\.",
        r"Invariant:\s*.*?\.",
        r"Proof:\s*Step\s*\d+",
        r"\bDeterministic\b",
        r"\bSoundness\b",
        r"\bACSL\b",
        r"\bState\s+Machine\b",
    )),
    re.IGNORECASE | re.DOTALL,
)
_REASONING_ENVELOPE_REGEX = re.compile(
    r"<thought>.*?</thought>|<think>.*?</think>",
    re.IGNORECASE | re.DOTALL,
)


def _tokenizer():
    corpus = [
        "Question café ☃\nUnicode answer naïve façade.",
        "<thought>premise</thought><citation>ISO C11</citation>",
        "SEI CERT MEM35-C and POSIX require deterministic behavior.",
        "Predicate: safe. Invariant: bounded. Proof: Step 2.",
        "literal <pad> token and empty input",
    ] * 24
    return ReasoningTokenizer.train(corpus, vocab_size=512)


def _trainer(tokenizer, seq_len=64):
    model = TinyLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        num_heads=4,
        n_layers=1,
        seq_len=seq_len,
    )
    return ReasoningModelTrainer(
        model, tokenizer=tokenizer, device=torch.device("cpu"))


def test_response_mask_uses_full_text_boundary_for_trailing_newline_prompt():
    tokenizer = ReasoningTokenizer.train(
        ["Question" + "\n" * n + "Answer" for n in range(1, 20)] * 30,
        vocab_size=512,
    )
    trainer = _trainer(tokenizer)
    prompt = "Question\n"
    text = prompt + "\nAnswer"
    prefix_ids = tokenizer.encode(prompt + "\n")
    full = tokenizer._tk.encode(text)
    assert len(prefix_ids) == 2
    assert full.offsets == [(0, 8), (8, 9), (9, 10), (10, 16)]
    batch = trainer.make_sft_batch([text], seq_len=16, prompts=[prompt])
    assert batch.labels[0, 2].item() == IGNORE_INDEX
    assert batch.labels[0, 3].item() == full.ids[3]
    preference = trainer.make_preference_batch(prompt, "Answer", "Answer", seq_len=16)
    assert preference.chosen_labels[0, 2].item() == IGNORE_INDEX
    assert preference.rejected_labels[0, 2].item() == IGNORE_INDEX


@pytest.mark.parametrize("prompt", ["Question", "Question\n", "caf\u00e9\n", ""])
@pytest.mark.parametrize("response", ["Answer", "\n\nAnswer"])
@pytest.mark.parametrize("seq_len", [4, 32])
def test_offset_masks_prompt_crossing_and_unicode_tokens(prompt, response, seq_len):
    text = prompt + "\n" + response
    tokenizer = ReasoningTokenizer.train([text] * 30, vocab_size=512)
    trainer = _trainer(tokenizer)
    batch = trainer.make_sft_batch([text], seq_len=seq_len, prompts=[prompt])
    encoded = tokenizer._tk.encode(text)
    for index, ((start, end), token_id) in enumerate(zip(encoded.offsets, encoded.ids)):
        if index >= seq_len - 1:
            break
        expected = IGNORE_INDEX if start < len(prompt) + 1 and end > start else token_id
        assert batch.labels[0, index].item() == expected


def test_phase4_accuracy_excludes_prompt_boundary_token():
    from run_phase4_disc_strength_ab import _per_bucket_eval

    tokenizer = ReasoningTokenizer.train(
        ["Question" + "\n" * n + "Answer" for n in range(1, 20)] * 30,
        vocab_size=512,
    )
    trainer = _trainer(tokenizer)
    prompt, response = "Question\n", "Answer"
    ids, _ = trainer.encode_text(prompt + "\n" + response, seq_len=16)
    logits = torch.full((1, 16, tokenizer.vocab_size), -10.0)
    for index in range(15):
        logits[0, index, ids[index + 1]] = 10.0
    logits[0, 1, :] = -10.0
    logits[0, 1, (ids[2].item() + 1) % tokenizer.vocab_size] = 10.0

    class FixedPredictions(torch.nn.Module):
        def forward(self, *_args):
            return logits

    trainer.model = FixedPredictions()
    result = _per_bucket_eval(trainer, [(prompt, response, 0.5)], 16, num_groups=1)
    assert result[0]["accuracy"] == 1.0
    assert result[0]["count"] == 1


def _legacy_encode_text(trainer, text, seq_len):
    tokenizer = trainer.tokenizer
    if tokenizer is not None:
        pad = tokenizer.pad_id
        full_ids = tokenizer.encode(text)
        if len(full_ids) > seq_len - 1:
            trainer.sft_truncation_count = (
                getattr(trainer, "sft_truncation_count", 0) + 1)
            token_ids = full_ids[: seq_len - 1] + [tokenizer.eos_id]
        else:
            token_ids = full_ids + [tokenizer.eos_id]
    else:
        pad = 0
        token_ids = [
            ((ord(char) % (trainer.vocab_size - 1)) + 1)
            for char in text[:seq_len]
        ]
    attention = [1] * len(token_ids)
    remaining = seq_len - len(token_ids)
    if remaining > 0:
        token_ids.extend([pad] * remaining)
        attention.extend([0] * remaining)
    return (
        torch.tensor(token_ids, dtype=torch.long),
        torch.tensor(attention, dtype=torch.bool),
    )


def _legacy_doxastele_mask(input_ids, tokenizer):
    """Frozen copy of the pre-optimization token-by-match algorithm."""
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    decode_cache = {}
    for row in range(input_ids.shape[0]):
        ids = input_ids[row].tolist()
        pieces = []
        for token_id in ids:
            piece = decode_cache.get(token_id)
            if piece is None:
                piece = tokenizer.decode([token_id])
                decode_cache[token_id] = piece
            pieces.append(piece)
        spans = []
        cursor = 0
        for piece in pieces:
            spans.append((cursor, cursor + len(piece)))
            cursor += len(piece)
        text = "".join(pieces)
        match_spans = [
            match.span()
            for regex in (_REASONING_ENVELOPE_REGEX, _LEGACY_AUTHORITY_REGEX)
            for match in regex.finditer(text)
        ]
        match_spans.sort()
        merged_spans = []
        for match_start, match_end in match_spans:
            if merged_spans and match_start <= merged_spans[-1][1]:
                merged_spans[-1] = (
                    merged_spans[-1][0],
                    max(merged_spans[-1][1], match_end),
                )
            else:
                merged_spans.append((match_start, match_end))
        for column, (token_start, token_end) in enumerate(spans):
            if token_end <= token_start:
                continue
            for match_start, match_end in merged_spans:
                if token_start < match_end and match_start < token_end:
                    mask[row, column] = True
                    break
    return mask


def _legacy_make_sft_batch(trainer, texts, seq_len, prompts=None):
    encoded = [
        _legacy_encode_text(trainer, text, seq_len)
        for text in texts
    ]
    input_ids = torch.stack([item[0] for item in encoded])
    attention_mask = torch.stack([item[1] for item in encoded])
    labels = input_ids.clone().masked_fill(~attention_mask, IGNORE_INDEX)
    if prompts is not None:
        for row, prompt in enumerate(prompts):
            prompt_len = min(
                len(trainer.tokenizer.encode(f"{prompt}\n")),
                labels.shape[-1],
            )
            labels[row, :prompt_len] = IGNORE_INDEX
    doxastele_mask = _legacy_doxastele_mask(
        input_ids, trainer.tokenizer)
    doxastele_mask &= labels.ne(IGNORE_INDEX)
    return SFTBatch(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        token_importance=doxastele_mask.float(),
        doxastele_mask=doxastele_mask,
    )


def _assert_sft_batch_equal(actual, expected):
    for field in (
        "input_ids",
        "labels",
        "attention_mask",
        "token_importance",
        "doxastele_mask",
    ):
        assert torch.equal(getattr(actual, field), getattr(expected, field)), field


@pytest.mark.parametrize("text,prompt", [
    ("Question\nAnswer", "Different"),
    ("Question extended\nAnswer", "Question"),
    ("QuestionAnswer", "Question"),
])
def test_sft_prompt_must_match_serialized_text_before_encoding(text, prompt, monkeypatch):
    trainer = _trainer(_tokenizer())
    def forbidden(*args, **kwargs):
        raise AssertionError("mismatched prompt reached tokenization")
    monkeypatch.setattr(trainer, "_encode_text_batch", forbidden)
    with pytest.raises(ValueError, match="prompt.*prefix"):
        trainer.make_sft_batch([text], prompts=[prompt], seq_len=64)


def test_batched_sft_prep_matches_frozen_legacy_reference():
    tokenizer = _tokenizer()
    prompts = [
        "",
        "Question café ☃",
        "Check special <thought>premise</thought>",
        "Long proof request",
    ]
    texts = [
        "\n",
        f"{prompts[1]}\nUnicode answer naïve façade.",
        (
            f"{prompts[2]}\n<citation>ISO C11</citation>; "
            "SEI CERT MEM35-C; POSIX; Deterministic Soundness."
        ),
        f"{prompts[3]}\n" + ("Invariant: bounded. Proof: Step 2. " * 30),
    ]
    legacy_trainer = _trainer(tokenizer)
    batched_trainer = _trainer(tokenizer)

    expected = _legacy_make_sft_batch(
        legacy_trainer, texts, seq_len=48, prompts=prompts)
    actual = batched_trainer.make_sft_batch(
        texts, seq_len=48, prompts=prompts)

    _assert_sft_batch_equal(actual, expected)
    assert int(actual.doxastele_mask.sum()) > 0
    assert getattr(batched_trainer, "sft_truncation_count", 0) == getattr(
        legacy_trainer, "sft_truncation_count", 0)


def test_batched_sft_prep_preserves_empty_text_and_legacy_mask_api():
    tokenizer = _tokenizer()
    legacy_trainer = _trainer(tokenizer)
    batched_trainer = _trainer(tokenizer)
    expected = _legacy_make_sft_batch(
        legacy_trainer, [""], seq_len=16)
    actual = batched_trainer.make_sft_batch([""], seq_len=16)
    _assert_sft_batch_equal(actual, expected)
    assert torch.equal(
        create_doxastele_mask(actual.input_ids, tokenizer),
        _legacy_doxastele_mask(actual.input_ids, tokenizer),
    )


def test_precomputed_doxastele_mask_preserves_exact_sft_batch():
    tokenizer = _tokenizer()
    trainer = _trainer(tokenizer)
    texts = [
        "Question café ☃\n<citation>ISO C11</citation>",
        "plain prompt\nplain answer",
    ]
    prompts = ["Question café ☃", "plain prompt"]
    expected = trainer.make_sft_batch(texts, seq_len=48, prompts=prompts)

    actual = trainer.make_sft_batch(
        texts,
        seq_len=48,
        prompts=prompts,
        _precomputed_doxastele_mask=expected.doxastele_mask.clone(),
    )

    _assert_sft_batch_equal(actual, expected)


def test_precomputed_doxastele_mask_rejects_type_dtype_shape_and_padding():
    tokenizer = _tokenizer()
    trainer = _trainer(tokenizer)
    texts = ["q\n<citation>ISO C11</citation>", "q2\nplain"]
    prompts = ["q", "q2"]
    expected = trainer.make_sft_batch(texts, seq_len=32, prompts=prompts)
    shape = expected.input_ids.shape

    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        trainer.make_sft_batch(
            texts,
            seq_len=32,
            prompts=prompts,
            _precomputed_doxastele_mask=[[False] * 32] * 2,
        )
    with pytest.raises(ValueError, match="dtype torch.bool"):
        trainer.make_sft_batch(
            texts,
            seq_len=32,
            prompts=prompts,
            _precomputed_doxastele_mask=torch.zeros(shape),
        )
    with pytest.raises(ValueError, match="shape/cardinality"):
        trainer.make_sft_batch(
            texts,
            seq_len=32,
            prompts=prompts,
            _precomputed_doxastele_mask=torch.zeros(
                (shape[0] - 1, shape[1]), dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="same device"):
        trainer.make_sft_batch(
            texts,
            seq_len=32,
            prompts=prompts,
            _precomputed_doxastele_mask=torch.zeros(
                shape, dtype=torch.bool, device="meta"),
        )

    marks_padding = expected.doxastele_mask.clone()
    padding = torch.nonzero(
        ~expected.attention_mask, as_tuple=False)[0].tolist()
    marks_padding[padding[0], padding[1]] = True
    with pytest.raises(ValueError, match="right-padding"):
        trainer.make_sft_batch(
            texts,
            seq_len=32,
            prompts=prompts,
            _precomputed_doxastele_mask=marks_padding,
        )

    marks_prompt = expected.doxastele_mask.clone()
    ignored_prompt = torch.nonzero(
        expected.labels.eq(IGNORE_INDEX) & expected.attention_mask,
        as_tuple=False,
    )[0].tolist()
    marks_prompt[ignored_prompt[0], ignored_prompt[1]] = True
    with pytest.raises(ValueError, match="unsupervised prompt"):
        trainer.make_sft_batch(
            texts,
            seq_len=32,
            prompts=prompts,
            _precomputed_doxastele_mask=marks_prompt,
        )


def test_preallocated_batch_padding_matches_scalar_rows_at_length_edges():
    tokenizer = _tokenizer()
    trainer = _trainer(tokenizer, seq_len=24)
    texts = [
        "",
        "short",
        "exact-ish Unicode café ☃",
        "SEI CERT MEM35-C " * 40,
    ]

    batch_ids, batch_mask = trainer._encode_text_batch(texts, seq_len=24)
    scalar_rows = [trainer.encode_text(text, seq_len=24) for text in texts]

    assert torch.equal(
        batch_ids, torch.stack([row_ids for row_ids, _ in scalar_rows]))
    assert torch.equal(
        batch_mask, torch.stack([row_mask for _, row_mask in scalar_rows]))


def test_preallocated_batch_padding_preserves_tokenizer_free_fallback():
    trainer = ReasoningModelTrainer(
        TinyLanguageModel(
            vocab_size=64,
            d_model=16,
            num_heads=4,
            n_layers=1,
            seq_len=16,
        ),
        tokenizer=None,
        device=torch.device("cpu"),
    )
    texts = ["", "a", "abcdefghijklmnop", "snowman ☃"]

    batch_ids, batch_mask = trainer._encode_text_batch(texts, seq_len=16)
    scalar_rows = [trainer.encode_text(text, seq_len=16) for text in texts]

    assert torch.equal(
        batch_ids, torch.stack([row_ids for row_ids, _ in scalar_rows]))
    assert torch.equal(
        batch_mask, torch.stack([row_mask for _, row_mask in scalar_rows]))


class _EncodeOnlyTokenizer:
    """Legacy tokenizer surface without the new native batch method."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    @property
    def vocab_size(self):
        return self._tokenizer.vocab_size

    @property
    def pad_id(self):
        return self._tokenizer.pad_id

    @property
    def eos_id(self):
        return self._tokenizer.eos_id

    def encode(self, text):
        return self._tokenizer.encode(text)

    def decode(self, ids):
        return self._tokenizer.decode(ids)


class _CountingBatchTokenizer(_EncodeOnlyTokenizer):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.batch_calls = []
        self.scalar_calls = 0

    def encode_batch(self, texts):
        self.batch_calls.append(list(texts))
        return self._tokenizer.encode_batch(texts)

    def encode(self, text):
        self.scalar_calls += 1
        return super().encode(text)


def test_sft_batch_tokenizer_encode_fallback_is_exact():
    tokenizer = _tokenizer()
    texts = ["q1\nISO C11", "q2\nUnicode café ☃"]
    prompts = ["q1", "q2"]
    native = _trainer(tokenizer).make_sft_batch(
        texts, seq_len=32, prompts=prompts)
    fallback = _trainer(_EncodeOnlyTokenizer(tokenizer)).make_sft_batch(
        texts, seq_len=32, prompts=prompts)
    _assert_sft_batch_equal(native, fallback)


def test_sft_batch_uses_native_batch_encoder_for_texts_and_prompts():
    tokenizer = _CountingBatchTokenizer(_tokenizer())
    texts = ["q1\nISO C11", "q2\nUnicode café ☃"]
    prompts = ["q1", "q2"]
    _trainer(tokenizer).make_sft_batch(
        texts, seq_len=32, prompts=prompts)
    assert tokenizer.batch_calls == [texts, ["q1\n", "q2\n"]]
    assert tokenizer.scalar_calls == 0


def test_sft_batch_bounds_malformed_unbounded_batch_encoder_output():
    tokenizer = _CountingBatchTokenizer(_tokenizer())
    yielded = 0

    def runaway(_texts):
        nonlocal yielded
        while True:
            yielded += 1
            yield []

    tokenizer.encode_batch = runaway
    with pytest.raises(ValueError, match="batch cardinality mismatch"):
        _trainer(tokenizer).make_sft_batch(
            ["q1\nISO C11", "q2\nUnicode café ☃"],
            seq_len=32,
        )
    assert yielded == 3


@pytest.mark.parametrize("bad", ["one row", b"one row"])
def test_make_sft_batch_rejects_bare_text_batch(bad):
    with pytest.raises(TypeError, match="texts.*bare"):
        _trainer(_tokenizer()).make_sft_batch(bad, seq_len=16)


@pytest.mark.parametrize("bad", ["one prompt", b"one prompt"])
def test_make_sft_batch_rejects_bare_prompt_batch(bad):
    with pytest.raises(TypeError, match="prompts.*bare"):
        _trainer(_tokenizer()).make_sft_batch(
            ["prompt\nresponse"], seq_len=16, prompts=bad)


@pytest.mark.parametrize("prompts", [[], ["p1", "p2"]])
def test_make_sft_batch_rejects_prompt_text_cardinality_mismatch(prompts):
    with pytest.raises(ValueError, match=r"prompts length .* != texts length"):
        _trainer(_tokenizer()).make_sft_batch(
            ["p1\nr1"], seq_len=16, prompts=prompts)
