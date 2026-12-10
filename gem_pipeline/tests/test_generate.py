import os, sys, torch
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as main_module
from main import TinyLanguageModel

def _m():
    return TinyLanguageModel(vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=16).eval()

def test_generate_respects_max_new_tokens():
    m = _m()
    out = m.generate(torch.tensor([[1, 5, 6]]), max_new_tokens=8)
    assert out.shape[1] == 3 + 8

def test_generate_stops_on_eos():
    m = _m()
    eos = out_first_token(m)
    out = m.generate(torch.tensor([[1, 5, 6]]), max_new_tokens=8, eos_id=eos)
    assert out[0, -1].item() == eos


@pytest.mark.parametrize("use_cache", [True, False])
def test_batched_generate_stops_after_each_row_emits_eos(monkeypatch, use_cache):
    m = _m()
    if not use_cache:
        monkeypatch.setattr(m, "_supports_kv_cache", lambda: False)
    monkeypatch.setattr(
        m, "_use_batched_greedy_eos_poll",
        lambda finished, greedy: bool(greedy),
    )
    eos = 2
    scripted = [
        torch.tensor([[eos], [5]]),
        torch.tensor([[7], [eos]]),
    ]

    def fake_sample_next_token(logits, **kwargs):
        assert scripted, "generate should have stopped after both rows reached EOS"
        return scripted.pop(0).to(logits.device)

    monkeypatch.setattr(m, "_sample_next_token", fake_sample_next_token)

    out = m.generate(
        torch.tensor([[1, 3], [1, 4]]),
        max_new_tokens=4,
        eos_id=eos,
    )

    assert out.tolist() == [
        [1, 3, eos, eos],
        [1, 4, 5, eos],
    ]
    assert not scripted


@pytest.mark.parametrize("use_cache", [True, False])
def test_greedy_eos_poll_slices_to_immediate_stop(monkeypatch, use_cache):
    m = _m()
    if not use_cache:
        monkeypatch.setattr(m, "_supports_kv_cache", lambda: False)
    monkeypatch.setattr(
        m, "_use_batched_greedy_eos_poll",
        lambda finished, greedy: bool(greedy),
    )
    calls = 0
    eos = 2

    def emit_eos(logits, **kwargs):
        nonlocal calls
        calls += 1
        return torch.full(
            (logits.shape[0], 1), eos, dtype=torch.long,
            device=logits.device,
        )

    monkeypatch.setattr(m, "_sample_next_token", emit_eos)
    prompt = torch.tensor([[1, 3]])

    out = m.generate(prompt, max_new_tokens=35, eos_id=eos)

    assert out.tolist() == [[1, 3, eos]]
    assert calls == 1


@pytest.mark.parametrize("use_cache", [True, False])
def test_greedy_eos_poll_no_eos_preserves_full_budget(monkeypatch, use_cache):
    m = _m()
    if not use_cache:
        monkeypatch.setattr(m, "_supports_kv_cache", lambda: False)
    monkeypatch.setattr(
        m, "_use_batched_greedy_eos_poll",
        lambda finished, greedy: bool(greedy),
    )
    calls = 0
    generated_id = 7

    def never_eos(logits, **kwargs):
        nonlocal calls
        calls += 1
        return torch.full(
            (logits.shape[0], 1), generated_id, dtype=torch.long,
            device=logits.device,
        )

    monkeypatch.setattr(m, "_sample_next_token", never_eos)
    prompt = torch.tensor([[1, 3]])
    budget = 35

    out = m.generate(prompt, max_new_tokens=budget, eos_id=2)

    assert out.shape[1] == prompt.shape[1] + budget
    assert out[:, prompt.shape[1]:].eq(generated_id).all()
    assert calls == budget


@pytest.mark.parametrize("use_cache", [True, False])
def test_greedy_eos_poll_slices_post_eager_stop(monkeypatch, use_cache):
    m = _m()
    if not use_cache:
        monkeypatch.setattr(m, "_supports_kv_cache", lambda: False)
    monkeypatch.setattr(
        m, "_use_batched_greedy_eos_poll",
        lambda finished, greedy: bool(greedy),
    )
    calls = 0
    eos = 2
    generated_id = 7

    def staggered_eos_after_eager_window(logits, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 9:
            tokens = [eos, generated_id]
        elif calls == 10:
            tokens = [generated_id, eos]
        else:
            tokens = [generated_id, generated_id]
        return torch.tensor(tokens, dtype=torch.long, device=logits.device).view(-1, 1)

    monkeypatch.setattr(
        m, "_sample_next_token", staggered_eos_after_eager_window)
    prompt = torch.tensor([[1, 3], [1, 4]])

    out = m.generate(prompt, max_new_tokens=20, eos_id=eos)

    assert out.tolist() == [
        [1, 3] + [generated_id] * 8 + [eos, eos],
        [1, 4] + [generated_id] * 9 + [eos],
    ]
    assert calls == 16


def test_greedy_eos_poll_survives_cached_context_reset(monkeypatch):
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2, seq_len=4,
    ).eval()
    eos = 2
    scripted = [5] * 8 + [eos] + [8] * 7
    cache_input_lengths = []
    original_cached_forward = m._forward_with_kv_cache

    monkeypatch.setattr(
        m, "_use_batched_greedy_eos_poll",
        lambda finished, greedy: bool(greedy),
    )

    def observed_cached_forward(input_ids, *args, **kwargs):
        cache_input_lengths.append(input_ids.shape[1])
        return original_cached_forward(input_ids, *args, **kwargs)

    def scripted_sample(logits, **kwargs):
        return torch.full(
            (logits.shape[0], 1), scripted.pop(0), dtype=torch.long,
            device=logits.device,
        )

    monkeypatch.setattr(m, "_forward_with_kv_cache", observed_cached_forward)
    monkeypatch.setattr(m, "_sample_next_token", scripted_sample)
    prompt = torch.tensor([[1, 3, 4]])

    out = m.generate(prompt, max_new_tokens=16, eos_id=eos)

    assert out.tolist() == [[1, 3, 4] + [5] * 8 + [eos]]
    assert not scripted
    assert m.seq_len in cache_input_lengths[1:]


@pytest.mark.parametrize("use_cache", [True, False])
def test_stochastic_eos_keeps_per_token_sampling_count(monkeypatch, use_cache):
    m = _m()
    if not use_cache:
        monkeypatch.setattr(m, "_supports_kv_cache", lambda: False)
    eos = 2
    scripted = [
        torch.tensor([[eos], [5]]),
        torch.tensor([[7], [eos]]),
    ]
    calls = 0

    def fake_sample_next_token(logits, **kwargs):
        nonlocal calls
        calls += 1
        return scripted.pop(0).to(logits.device)

    monkeypatch.setattr(m, "_sample_next_token", fake_sample_next_token)

    out = m.generate(
        torch.tensor([[1, 3], [1, 4]]),
        max_new_tokens=40,
        eos_id=eos,
        greedy=False,
    )

    assert out.tolist() == [
        [1, 3, eos, eos],
        [1, 4, 5, eos],
    ]
    assert calls == 2
    assert not scripted

def out_first_token(m):
    with torch.no_grad():
        return int(torch.argmax(m(torch.tensor([[1, 5, 6]]))[0, -1]).item())

def test_generate_truncates_context_to_seq_len():
    m = _m()  # seq_len=16
    out = m.generate(torch.arange(1, 21).view(1, 20), max_new_tokens=3)  # prompt > seq_len
    assert out.shape[1] == 20 + 3  # no crash; context internally truncated


def test_generate_uses_cached_decode_instead_of_full_forward_per_token(monkeypatch):
    m = _m()
    calls = 0
    original_forward = m.forward

    def counted_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(m, "forward", counted_forward)

    m.generate(torch.tensor([[1, 5, 6]]), max_new_tokens=4)

    assert calls <= 1


def test_generate_cached_greedy_matches_full_context_baseline():
    m = _m()
    prompt = torch.tensor([[1, 5, 6]])
    expected = prompt.clone()
    for _ in range(4):
        logits = m(expected[:, -m.seq_len:])[:, -1, :]
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        expected = torch.cat([expected, nxt], dim=1)

    actual = m.generate(prompt, max_new_tokens=4)

    assert torch.equal(actual, expected)


def test_generate_cached_greedy_matches_full_context_after_window_reset():
    m = _m()
    prompt = (torch.arange(1, 15) % m.vocab_size).view(1, 14)

    expected = m._generate_full_context(prompt, max_new_tokens=6)
    actual = m.generate(prompt, max_new_tokens=6)

    assert torch.equal(actual, expected)


def test_cached_multi_token_continuation_remains_causal():
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_kv_heads=2,
        n_layers=2, seq_len=16,
    ).eval()
    prefix = torch.tensor([[1, 5, 6]])
    continuation = torch.tensor([[7, 8, 9]])

    with torch.no_grad():
        _, cache = m._forward_with_kv_cache(prefix)
        cached_logits, cache = m._forward_with_kv_cache(
            continuation, cache)
        full_logits = m(torch.cat([prefix, continuation], dim=1))

    assert cache[0][0].shape[-2] == 6
    assert torch.allclose(
        cached_logits, full_logits[:, -continuation.shape[1]:],
        atol=1e-5, rtol=1e-5,
    )


@pytest.mark.parametrize("n_kv_heads", [2, 4])
@pytest.mark.parametrize("continuation_length", [1, 3])
def test_preallocated_cache_is_bit_exact_to_append_cache(
    n_kv_heads, continuation_length,
):
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4,
        n_kv_heads=n_kv_heads, n_layers=2, seq_len=16,
    ).eval()
    prefix = torch.tensor([[1, 5, 6], [1, 7, 8]])
    continuation = torch.tensor([
        [9, 10, 11],
        [12, 13, 14],
    ])[:, :continuation_length]

    with torch.inference_mode():
        _, append_cache = m._forward_with_kv_cache(prefix)
        preallocated = m._preallocate_kv_cache(append_cache, capacity=12)
        expected_logits, expected_cache = m._forward_with_kv_cache(
            continuation, append_cache)
        actual_logits, actual_cache = m._forward_with_kv_cache(
            continuation, preallocated, cache_length=prefix.shape[1])
        full_logits = m(torch.cat([prefix, continuation], dim=1))

    valid_length = prefix.shape[1] + continuation_length
    assert torch.equal(actual_logits, expected_logits)
    assert torch.allclose(
        actual_logits,
        full_logits[:, -continuation_length:],
        atol=1e-5,
        rtol=1e-5,
    )
    for (expected_k, expected_v), (actual_k, actual_v) in zip(
        expected_cache, actual_cache,
    ):
        assert actual_k.shape[-2] == 12
        assert actual_v.shape[-2] == 12
        assert torch.equal(actual_k[:, :, :valid_length, :], expected_k)
        assert torch.equal(actual_v[:, :, :valid_length, :], expected_v)


@pytest.mark.parametrize("bad_cache_length", [True, -1, 1.5, "3"])
def test_preallocated_cache_rejects_invalid_cache_length(bad_cache_length):
    m = _m()
    prefix = torch.tensor([[1, 5, 6]])

    with torch.inference_mode():
        _, cache = m._forward_with_kv_cache(prefix)
        preallocated = m._preallocate_kv_cache(cache, capacity=8)
        with pytest.raises(ValueError, match="cache_length"):
            m._forward_with_kv_cache(
                torch.tensor([[7]]), preallocated,
                cache_length=bad_cache_length)


@pytest.mark.parametrize("bad_capacity", [True, 0, 17, 2, 8.5])
def test_preallocated_cache_rejects_invalid_capacity(bad_capacity):
    m = _m()
    prefix = torch.tensor([[1, 5, 6]])

    with torch.inference_mode():
        _, cache = m._forward_with_kv_cache(prefix)
        with pytest.raises(ValueError, match="capacity"):
            m._preallocate_kv_cache(cache, capacity=bad_capacity)


def test_preallocated_cache_rejects_length_above_capacity():
    m = _m()
    prefix = torch.tensor([[1, 5, 6]])

    with torch.inference_mode():
        _, cache = m._forward_with_kv_cache(prefix)
        preallocated = m._preallocate_kv_cache(cache, capacity=8)
        with pytest.raises(ValueError, match="exceeds.*capacity"):
            m._forward_with_kv_cache(
                torch.tensor([[7]]), preallocated, cache_length=9)


def test_cached_generate_reuses_power_of_two_rope_tables(monkeypatch):
    m = _m()
    prompt = torch.tensor([[1, 5, 6]])
    calls = []
    original = main_module._rope_cache

    def counted(seq_len, *args, **kwargs):
        calls.append(seq_len)
        return original(seq_len, *args, **kwargs)

    monkeypatch.setattr(main_module, "_rope_cache", counted)

    m.generate(prompt, max_new_tokens=4)

    assert calls == [4, 4, 8, 8]


def test_cached_generate_reuses_preallocated_cache_storage(monkeypatch):
    m = _m()
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_CACHE_BYTES", 0)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_NEW_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_LONG_DECODE_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_APPEND_TOKENS", 1)
    calls = []
    original = m._forward_with_kv_cache

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((
            kwargs.get("cache_length"),
            result[1][0][0].shape[-2],
        ))
        return result

    monkeypatch.setattr(m, "_forward_with_kv_cache", observed)

    m.generate(torch.tensor([[1, 5, 6]]), max_new_tokens=4)

    assert calls == [
        (None, 3),
        (3, 6),
        (4, 6),
        (5, 6),
    ]


def test_short_cached_generate_keeps_append_cache(monkeypatch):
    m = _m()

    def fail(*args, **kwargs):
        raise AssertionError("short generation must not preallocate the KV cache")

    monkeypatch.setattr(m, "_preallocate_kv_cache", fail)

    out = m.generate(torch.tensor([[1, 5, 6]]), max_new_tokens=4)

    assert out.shape == (1, 7)


def test_near_full_cached_generate_does_not_preallocate(monkeypatch):
    m = _m()
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_CACHE_BYTES", 0)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_NEW_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_LONG_DECODE_TOKENS", 2)
    prompt = torch.arange(1, m.seq_len).view(1, -1)

    def fail(*args, **kwargs):
        raise AssertionError(
            "near-full context cannot amortize KV preallocation")

    monkeypatch.setattr(m, "_preallocate_kv_cache", fail)

    out = m.generate(prompt, max_new_tokens=4)

    assert out.shape == (1, prompt.shape[1] + 4)


@pytest.mark.parametrize(
    ("eos_step", "expected_preallocations"),
    [(1, 0), (9, 0)],
)
def test_eos_cached_generate_does_not_preallocate(
    monkeypatch, eos_step, expected_preallocations,
):
    m = _m()
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_CACHE_BYTES", 0)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_NEW_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_LONG_DECODE_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_APPEND_TOKENS", 1)
    eos = 2
    sample_calls = 0
    preallocation_calls = 0
    original_preallocate = m._preallocate_kv_cache

    def scripted_sample(logits, **kwargs):
        nonlocal sample_calls
        sample_calls += 1
        token = eos if sample_calls == eos_step else 7
        return torch.full(
            (logits.shape[0], 1), token, dtype=torch.long,
            device=logits.device,
        )

    def observed_preallocate(*args, **kwargs):
        nonlocal preallocation_calls
        preallocation_calls += 1
        return original_preallocate(*args, **kwargs)

    monkeypatch.setattr(m, "_sample_next_token", scripted_sample)
    monkeypatch.setattr(m, "_preallocate_kv_cache", observed_preallocate)

    out = m.generate(
        torch.tensor([[1, 5, 6]]), max_new_tokens=12, eos_id=eos)

    assert out.shape == (1, 3 + eos_step)
    assert preallocation_calls == expected_preallocations


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_cached_generate_keeps_append_cache(monkeypatch):
    m = _m().cuda()
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_CACHE_BYTES", 0)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_NEW_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_LONG_DECODE_TOKENS", 2)
    monkeypatch.setattr(m, "_KV_PREALLOC_MIN_APPEND_TOKENS", 1)
    prompt = torch.tensor([[1, 5, 6]], device="cuda")
    cache_lengths = []
    original = m._forward_with_kv_cache

    def observed(*args, **kwargs):
        cache_lengths.append(kwargs.get("cache_length"))
        return original(*args, **kwargs)

    def fail(*args, **kwargs):
        raise AssertionError("unmeasured CUDA cache layout must stay unchanged")

    monkeypatch.setattr(m, "_forward_with_kv_cache", observed)
    monkeypatch.setattr(m, "_preallocate_kv_cache", fail)

    out = m.generate(prompt, max_new_tokens=4)

    assert out.shape == (1, 7)
    assert cache_lengths == [None, None, None, None]


def test_cached_generate_skips_unused_terminal_forward(monkeypatch):
    m = _m()
    calls = 0
    original = m._forward_with_kv_cache

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(m, "_forward_with_kv_cache", counted)

    m.generate(torch.tensor([[1, 5, 6]]), max_new_tokens=4)

    assert calls == 4


def test_cached_generate_zero_tokens_skips_model_forward(monkeypatch):
    m = _m()
    prompt = torch.tensor([[1, 5, 6]])

    def fail(*args, **kwargs):
        raise AssertionError("zero-token generation must not run the model")

    monkeypatch.setattr(m, "_forward_with_kv_cache", fail)

    assert m.generate(prompt, max_new_tokens=0) is prompt


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_runs_inference_internally_but_returns_normal_mutable_tensor(
    monkeypatch, use_cache,
):
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2,
        seq_len=16, use_mla=not use_cache,
    ).eval()
    prompt = torch.tensor([[1, 5, 6]])
    with torch.no_grad():
        expected = m._generate_full_context(prompt, max_new_tokens=4)

    inference_flags = []
    if use_cache:
        original = m._forward_with_kv_cache

        def observed(*args, **kwargs):
            inference_flags.append(torch.is_inference_mode_enabled())
            return original(*args, **kwargs)

        monkeypatch.setattr(m, "_forward_with_kv_cache", observed)
    else:
        original = m.forward

        def observed(*args, **kwargs):
            inference_flags.append(torch.is_inference_mode_enabled())
            return original(*args, **kwargs)

        monkeypatch.setattr(m, "forward", observed)

    # The public boundary guarantees a regular tensor even when an enclosing
    # caller has enabled inference mode.
    with torch.inference_mode():
        actual = m.generate(prompt, max_new_tokens=4)

    assert inference_flags and all(inference_flags)
    assert torch.equal(actual, expected)
    assert not torch.is_inference(actual)

    original_first = actual[0, 0].item()
    actual[0, 0] += 1
    assert actual[0, 0].item() == original_first + 1

    scale = torch.tensor(1.0, requires_grad=True)
    (actual.float().sum() * scale).backward()
    assert scale.grad is not None


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_does_not_poison_rope_cache_for_autograd(use_cache):
    main_module._rope_cache.cache_clear()
    m = TinyLanguageModel(
        vocab_size=64, d_model=32, num_heads=4, n_layers=2,
        seq_len=16, use_mla=not use_cache,
    )
    prompt = torch.tensor([[1, 5, 6]])

    m.generate(prompt, max_new_tokens=2)

    # Cached decode rounds the prompt's RoPE span up to four; the fallback
    # keeps its exact length.  Reuse the populated LRU entry under autograd.
    training_ids = (
        torch.tensor([[1, 5, 6, 7]]) if use_cache else prompt
    )
    m(training_ids).sum().backward()

    assert m.embed.weight.grad is not None


def test_generate_public_clone_preserves_no_grad_boundary(monkeypatch):
    m = _m()
    tracked = torch.tensor([1.0], requires_grad=True)

    def fake_generate(*args, **kwargs):
        return tracked

    monkeypatch.setattr(m, "_generate_inference", fake_generate)

    actual = m.generate(torch.tensor([[1]]), max_new_tokens=1)

    assert not torch.is_inference(actual)
    assert not actual.requires_grad
    assert actual.grad_fn is None


@pytest.mark.parametrize(
    ("context", "expected_inference", "expected_grad"),
    [
        (torch.enable_grad, False, True),
        (torch.no_grad, False, False),
        (torch.inference_mode, True, False),
    ],
)
def test_rope_cache_normalizes_inference_without_changing_grad_mode(
    context, expected_inference, expected_grad,
):
    main_module._rope_cache.cache_clear()
    with context():
        caller_mode = (
            torch.is_inference_mode_enabled(),
            torch.is_grad_enabled(),
        )
        cos, sin = main_module._rope_cache(
            7, 8, 10000.0, torch.device("cpu"), torch.float32,
        )
        mode_after_miss = (
            torch.is_inference_mode_enabled(),
            torch.is_grad_enabled(),
        )

    assert caller_mode == (expected_inference, expected_grad)
    assert mode_after_miss == caller_mode
    assert not torch.is_inference(cos)
    assert not torch.is_inference(sin)
