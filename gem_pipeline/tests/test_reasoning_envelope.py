from reasoning_envelope import (
    CANONICAL_REASONING_TAGS,
    LEGACY_REASONING_TAGS,
    prompt_with_reasoning_seed,
    reasoning_format_from_run_config,
    reasoning_tags_for_format,
    reasoning_format_for_tokenizer,
    reasoning_tags_for_tokenizer,
    split_reasoning_response,
    split_seeded_reasoning_completion,
    validate_canonical_reasoning_response,
)


class _Tokenizer:
    def __init__(self, native):
        self.has_native_think_tokens = native


def test_reasoning_prompt_requires_explicit_checkpoint_format():
    native = _Tokenizer(True)
    legacy = _Tokenizer(False)

    assert reasoning_tags_for_tokenizer(native) == CANONICAL_REASONING_TAGS
    assert reasoning_tags_for_tokenizer(legacy) == LEGACY_REASONING_TAGS
    assert reasoning_format_for_tokenizer(native) == "think-v1"
    assert reasoning_format_for_tokenizer(legacy) == "thought-legacy"
    assert prompt_with_reasoning_seed("task", native) == "task\n<thought>\n"
    assert prompt_with_reasoning_seed("task", legacy) == "task\n<thought>\n"
    assert prompt_with_reasoning_seed(
        "task", native, "think-v1") == "task\n<think>\n"
    assert reasoning_format_from_run_config(None) == "thought-legacy"
    assert reasoning_format_from_run_config({}) == "thought-legacy"
    assert reasoning_format_from_run_config(
        {"reasoning_format": "think-v1"}) == "think-v1"
    assert reasoning_tags_for_format("think-v1") == CANONICAL_REASONING_TAGS


def test_canonical_prompt_rejects_legacy_tokenizer():
    try:
        prompt_with_reasoning_seed("task", _Tokenizer(False), "think-v1")
    except ValueError as exc:
        assert "native" in str(exc)
    else:
        raise AssertionError("accepted think-v1 with a legacy tokenizer")


def test_seeded_completion_accepts_canonical_and_legacy_closers():
    assert split_seeded_reasoning_completion(
        "derive carefully</think>\nint f(void){return 1;}"
    ) == ("derive carefully", "int f(void){return 1;}", True)
    assert split_seeded_reasoning_completion(
        "legacy derivation</thought>\nanswer"
    ) == ("legacy derivation", "answer", True)


def test_seeded_completion_requires_a_close_before_code():
    assert split_seeded_reasoning_completion(
        "int f(void){return 1;}"
    ) == ("int f(void){return 1;}", "", False)


def test_seeded_completion_preserves_close_shaped_text_in_answer():
    completion = (
        "derive</think>\n"
        'const char *tag = "</think>"; return tag[0];'
    )
    assert split_seeded_reasoning_completion(completion) == (
        "derive",
        'const char *tag = "</think>"; return tag[0];',
        True,
    )


def test_full_response_requires_a_leading_envelope_and_reads_both_schemas():
    assert split_reasoning_response(
        "<think>proof</think>\nanswer"
    ) == ("proof", "answer", True)
    assert split_reasoning_response(
        "<thought>legacy</thought>\nanswer"
    ) == ("legacy", "answer", True)
    plain = 'const char *tag = "</think>";'
    assert split_reasoning_response(plain) == (None, plain, False)


def test_full_response_fails_closed_on_unclosed_leading_envelope():
    assert split_reasoning_response("<think>unfinished") == (
        "unfinished",
        "",
        False,
    )


def test_full_response_rejects_mismatched_envelope_delimiters():
    assert split_reasoning_response("<think>proof</thought>answer") == (
        "proof</thought>answer",
        "",
        False,
    )


def test_canonical_response_validation_ignores_answer_tag_literals():
    assert validate_canonical_reasoning_response(
        '<think>proof</think>const char *s = "<thought>literal</thought>";'
    ) == ("proof", 'const char *s = "<thought>literal</thought>";')


def test_canonical_response_validation_rejects_legacy_malformed_and_nested():
    for response in (
        "<thought>legacy</thought>answer",
        "<think>unclosed",
        "<think><thought>nested</thought></think>answer",
        "<think>mismatch</thought>answer",
        " <think>leading space</think>answer",
        "<think></think>answer",
    ):
        try:
            validate_canonical_reasoning_response(response)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted malformed response: {response!r}")
