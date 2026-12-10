"""Exact serialization checks; this codec is not an enabled training format."""
import itertools

import pytest
import reasoning_envelope as envelope


BODIES = ["", "plain proof", "  padded\nproof\t ", "<think>", "</think>",
          "<thought>literal</thought>", 'a "quote" and \\ backslash',
          r"literal \u003c and &lt;", "\x00\r\n\t", "caf\u00e9 \u2200 \U0001f642"]
ANSWERS = ["", "answer", " \nanswer\t ", "</think>\n<thought>", r"\u003c"]


@pytest.mark.parametrize("body,answer", list(itertools.product(BODIES, ANSWERS)))
def test_lossless_roundtrip(body, answer):
    text = envelope.encode_lossless_reasoning_response(body, answer)
    assert envelope.decode_lossless_reasoning_response(text) == (body, answer)
    encoded_body = text[len("<think>"):text.index("</think>")]
    assert "<" not in encoded_body


def test_literal_delimiter_collision_is_eliminated():
    left = ("A\n</think>\nB", "C")
    right = ("A", "B\n</think>\nC")
    assert envelope.encode_lossless_reasoning_response(*left) != envelope.encode_lossless_reasoning_response(*right)


def test_bounded_adversarial_pairs_have_unique_exact_encodings():
    atoms = ["x", "</think>\n", "<thought>", '"', "\\", "\n", " "]
    texts = sorted({"".join(parts) for size in range(3)
                    for parts in itertools.product(atoms, repeat=size)})
    seen = {}
    for body, answer in itertools.product(texts, repeat=2):
        encoded = envelope.encode_lossless_reasoning_response(body, answer)
        assert encoded not in seen
        seen[encoded] = (body, answer)
        assert envelope.decode_lossless_reasoning_response(encoded) == (body, answer)
    assert len(seen) == 3249


@pytest.mark.parametrize("text", [
    '<think>"proof"</think>',
    '<think>plain proof</think>\nanswer',
    '<thought>"proof"</thought>\nanswer',
    ' <think>"proof"</think>\nanswer',
    '<think>["proof"]</think>\nanswer',
    '<think>"proof" "extra"</think>\nanswer',
    '<think> "proof" </think>\nanswer',
    '<think>"<thought>"</think>\nanswer',
    '<think>"\\u0070roof"</think>\nanswer',
    '<think>"proof"</think>\r\nanswer',
    '<think>"unterminated</think>\nanswer',
])
def test_malformed_or_noncanonical_encoding_rejects(text):
    with pytest.raises(ValueError):
        envelope.decode_lossless_reasoning_response(text)


@pytest.mark.parametrize("value", [None, 1, [], {}])
def test_codec_requires_strings(value):
    with pytest.raises(TypeError):
        envelope.encode_lossless_reasoning_response(value, "answer")
    with pytest.raises(TypeError):
        envelope.encode_lossless_reasoning_response("body", value)
    with pytest.raises(TypeError):
        envelope.decode_lossless_reasoning_response(value)


def test_staged_codec_is_not_an_enabled_training_format():
    with pytest.raises(ValueError, match="unsupported reasoning_format"):
        envelope.normalize_reasoning_format("think-json-v1")
