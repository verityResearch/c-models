from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
VERIFY_GGUF = REPO / "gem_pipeline" / "cstrict_verify" / "verify_gguf.c"


def test_verify_gguf_validates_cli_tokens_and_buffer_sizes():
    source = VERIFY_GGUF.read_text(encoding="utf-8")

    assert "strtol(argv[2 + i], &end, 10)" in source
    assert "value < INT32_MIN || value > INT32_MAX" in source
    assert "tokens[i] < 0 || (int64_t)tokens[i] >= n_vocab" in source
    assert "checked_mul_i64" in source
    assert "checked_bytes_i64" in source
    assert "scratch buffer size overflow" in source
    assert "logits buffer size overflow" in source
    assert "hp.arch != LC_ARCH_LLAMA" in source
    assert "n_tokens > n_ctx" in source
    assert "n_embd % n_head != 0" in source
    assert "n_head % n_head_kv != 0" in source
    assert "(int64_t)hp.n_rot != n_embd / n_head" in source
    assert "!isfinite(rope_freq_base)" in source
    assert "!isfinite(logits[i])" in source


def test_verify_gguf_cmake_enforces_strict_c11_warnings():
    cmake = (VERIFY_GGUF.parent / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )
    assert "CMAKE_C_STANDARD_REQUIRED ON" in cmake
    assert "CMAKE_C_EXTENSIONS OFF" in cmake
    assert "-Wall -Wextra -Wpedantic -Werror" in cmake
