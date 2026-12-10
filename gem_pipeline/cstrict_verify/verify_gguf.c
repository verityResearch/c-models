/* verify_gguf.c -- Task 7 harness (lives in c-models, links c-strict READ-ONLY).
 *
 * Prove a GGUF exported by gem_pipeline/export_gguf.py loads and forwards on the
 * strict-C llama port:
 *   slurp file -> lc_gguf_parse -> lc_gguf_load_vocab_type (assert BPE)
 *               -> lc_hparams_load -> lc_gguf_load_model_q -> lc_model_forward_q
 *
 * Usage: verify_gguf <model.gguf> [tok0 tok1 ...]   (default tokens: 1 2 3 0)
 *
 * On success prints:
 *   LOAD_OK n_vocab=.. n_layer=..
 *   FORWARD_OK argmax=<id>            (argmax of the LAST token position)
 *   LOGITS: f0 f1 ... f{n_vocab-1}    (the LAST position's full logit row, %.6g)
 * and exits 0. Any error prints a clear message to stderr and exits nonzero.
 * The harness never writes a file.
 */
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llamachat/forward.h"
#include "llamachat/gguf.h"
#include "llamachat/hparams.h"
#include "llamachat/model_load.h"
#include "llamachat/vocab.h"

/* Generous static caps: a tiny llama GGUF has ~21 tensors and a few dozen KV
 * entries (the tokenizer tokens/merges are single array KVs, not per-token). */
#define KV_CAP        1024
#define TENSOR_CAP    4096
#define MAX_LAYERS    256
#define MAX_FORWARD_TOKENS 4096
#define ARENA_BYTES   (64u * 1024u * 1024u)

static uint8_t *slurp(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open '%s'\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "ERROR: fseek failed on '%s'\n", path);
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fprintf(stderr, "ERROR: ftell failed on '%s'\n", path);
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fprintf(stderr, "ERROR: out of memory slurping %ld bytes\n", sz);
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        fprintf(stderr, "ERROR: short read on '%s' (%zu of %ld)\n", path, got, sz);
        free(buf);
        return NULL;
    }
    *out_size = (size_t)sz;
    return buf;
}

static int checked_add_i64(int64_t a, int64_t b, int64_t *out) {
    if (a < 0 || b < 0 || a > INT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int checked_mul_i64(int64_t a, int64_t b, int64_t *out) {
    if (a < 0 || b < 0) return 0;
    if (a != 0 && b > INT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int checked_bytes_i64(int64_t count, size_t elem_size, size_t *out) {
    if (count <= 0) return 0;
    if ((uint64_t)count > SIZE_MAX / elem_size) return 0;
    *out = (size_t)count * elem_size;
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [tok0 tok1 ...]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];

    /* Tokens: from argv or default {1,2,3,0}. */
    int32_t default_tokens[] = {1, 2, 3, 0};
    int32_t *tokens = NULL;
    int64_t n_tokens = 0;
    if (argc > 2) {
        n_tokens = argc - 2;
        tokens = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_tokens);
        if (!tokens) {
            fprintf(stderr, "ERROR: OOM allocating tokens\n");
            return 1;
        }
        for (int64_t i = 0; i < n_tokens; i++) {
            char *end = NULL;
            errno = 0;
            long value = strtol(argv[2 + i], &end, 10);
            if (errno != 0 || end == argv[2 + i] || *end != '\0'
                    || value < INT32_MIN || value > INT32_MAX) {
                fprintf(stderr, "ERROR: invalid token id '%s'\n", argv[2 + i]);
                free(tokens);
                return 1;
            }
            tokens[i] = (int32_t)value;
        }
    } else {
        n_tokens = 4;
        tokens = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_tokens);
        if (!tokens) {
            fprintf(stderr, "ERROR: OOM allocating tokens\n");
            return 1;
        }
        memcpy(tokens, default_tokens, sizeof(default_tokens));
    }

    int rc = 1;
    uint8_t *base = NULL;
    size_t base_size = 0;
    LcGgufKv *kvs = NULL;
    LcGgufTensorInfo *tinfos = NULL;
    void *arena = NULL;
    LcLayerWeightsQ *layers = NULL;
    int32_t *pos = NULL;
    int32_t *pos_scratch = NULL;
    float *scratch = NULL;
    float *logits = NULL;

    base = slurp(path, &base_size);
    if (!base) goto done;

    kvs = (LcGgufKv *)malloc(sizeof(LcGgufKv) * KV_CAP);
    tinfos = (LcGgufTensorInfo *)malloc(sizeof(LcGgufTensorInfo) * TENSOR_CAP);
    if (!kvs || !tinfos) {
        fprintf(stderr, "ERROR: OOM allocating GGUF parse buffers\n");
        goto done;
    }

    LcGgufFile file;
    if (!lc_gguf_parse(base, base_size, kvs, KV_CAP, tinfos, TENSOR_CAP, &file)) {
        fprintf(stderr, "ERROR: lc_gguf_parse failed\n");
        goto done;
    }

    LcVocabType vtype;
    if (!lc_gguf_load_vocab_type(&file, &vtype)) {
        fprintf(stderr, "ERROR: lc_gguf_load_vocab_type failed\n");
        goto done;
    }
    if (vtype != LC_VOCAB_TYPE_BPE) {
        fprintf(stderr, "ERROR: expected LC_VOCAB_TYPE_BPE (2), got %d\n", (int)vtype);
        goto done;
    }

    LcHparams hp;
    if (!lc_hparams_load(&file, &hp)) {
        fprintf(stderr, "ERROR: lc_hparams_load failed\n");
        goto done;
    }
    if (hp.arch != LC_ARCH_LLAMA) {
        fprintf(stderr, "ERROR: unsupported architecture '%s'\n",
                lc_arch_name(hp.arch));
        goto done;
    }
    if (hp.n_layer == 0 || (size_t)hp.n_layer > MAX_LAYERS) {
        fprintf(stderr, "ERROR: n_layer=%u out of range (max %d)\n", hp.n_layer, MAX_LAYERS);
        goto done;
    }

    arena = malloc(ARENA_BYTES);
    layers = (LcLayerWeightsQ *)malloc(sizeof(LcLayerWeightsQ) * MAX_LAYERS);
    if (!arena || !layers) {
        fprintf(stderr, "ERROR: OOM allocating arena/layers\n");
        goto done;
    }

    LcModelQ model;
    size_t arena_used = 0;
    if (!lc_gguf_load_model_q(&file, base, base_size, &hp, arena, ARENA_BYTES,
                              &arena_used, layers, &model)) {
        fprintf(stderr, "ERROR: lc_gguf_load_model_q failed (arena_used=%zu)\n", arena_used);
        goto done;
    }

    printf("LOAD_OK n_vocab=%lld n_layer=%u\n", (long long)model.n_vocab, hp.n_layer);

    /* hparams that drive the forward. */
    int64_t n_embd = (int64_t)hp.n_embd;
    int64_t n_ff = (int64_t)hp.n_ff;
    int64_t n_layer = (int64_t)hp.n_layer;
    int64_t n_head = (int64_t)hp.n_head;
    int64_t n_head_kv = (int64_t)hp.n_head_kv;
    int64_t n_ctx = (int64_t)hp.n_ctx_train;
    int64_t n_vocab = model.n_vocab;
    if (n_tokens <= 0 || n_tokens > MAX_FORWARD_TOKENS
            || n_vocab <= 0 || n_embd <= 0 || n_ff <= 0
            || n_layer <= 0 || n_head <= 0 || n_head_kv <= 0
            || n_ctx <= 0 || n_tokens > n_ctx
            || n_embd % n_head != 0 || n_head % n_head_kv != 0
            || (int64_t)hp.n_rot != n_embd / n_head) {
        fprintf(stderr,
                "ERROR: invalid forward dimensions "
                "tokens=%lld vocab=%lld embd=%lld ff=%lld layer=%lld "
                "head=%lld head_kv=%lld ctx=%lld rot=%u\n",
                (long long)n_tokens, (long long)n_vocab, (long long)n_embd,
                (long long)n_ff, (long long)n_layer, (long long)n_head,
                (long long)n_head_kv, (long long)n_ctx, hp.n_rot);
        goto done;
    }
    for (int64_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || (int64_t)tokens[i] >= n_vocab) {
            fprintf(stderr, "ERROR: token id %d out of range for vocab %lld\n",
                    tokens[i], (long long)n_vocab);
            goto done;
        }
    }

    float rope_freq_base = hp.rope_freq_base;
    float rms_eps = hp.f_norm_rms_eps;
    if (!isfinite(rope_freq_base) || rope_freq_base <= 0.0f
            || !isfinite(rms_eps) || rms_eps <= 0.0f) {
        fprintf(stderr,
                "ERROR: invalid RoPE/RMS metadata rope=%g rms_eps=%g\n",
                (double)rope_freq_base, (double)rms_eps);
        goto done;
    }

    /* positions 0..n-1 */
    size_t pos_bytes = 0;
    if (!checked_bytes_i64(n_tokens, sizeof(int32_t), &pos_bytes)) {
        fprintf(stderr, "ERROR: position buffer size overflow\n");
        goto done;
    }
    pos = (int32_t *)malloc(pos_bytes);
    if (!pos) {
        fprintf(stderr, "ERROR: OOM allocating positions\n");
        goto done;
    }
    for (int64_t i = 0; i < n_tokens; i++) pos[i] = (int32_t)i;

    /* Scratch per the lc_model_forward_q doc comment:
     *   13*n_embd*n_tokens + 2*n_tokens + n_embd + 2*n_ff + max(n_embd, n_ff) floats.
     * Use the formula plus generous slack. */
    int64_t max_ef = (n_embd > n_ff) ? n_embd : n_ff;
    int64_t term = 0, scratch_floats = 0;
    if (!checked_mul_i64(13, n_embd, &term)
            || !checked_mul_i64(term, n_tokens, &scratch_floats)
            || !checked_mul_i64(2, n_tokens, &term)
            || !checked_add_i64(scratch_floats, term, &scratch_floats)
            || !checked_add_i64(scratch_floats, n_embd, &scratch_floats)
            || !checked_mul_i64(2, n_ff, &term)
            || !checked_add_i64(scratch_floats, term, &scratch_floats)
            || !checked_add_i64(scratch_floats, max_ef, &scratch_floats)
            || !checked_add_i64(scratch_floats, 4096, &scratch_floats)) {
        fprintf(stderr, "ERROR: scratch buffer size overflow\n");
        goto done;
    }
    size_t scratch_bytes = 0;
    if (!checked_bytes_i64(scratch_floats, sizeof(float), &scratch_bytes)) {
        fprintf(stderr, "ERROR: scratch allocation size overflow\n");
        goto done;
    }
    scratch = (float *)malloc(scratch_bytes);

    int64_t pos_scratch_n = 0;
    if (!checked_mul_i64(n_head, n_tokens, &pos_scratch_n)
            || !checked_add_i64(pos_scratch_n, 64, &pos_scratch_n)) {
        fprintf(stderr, "ERROR: position scratch size overflow\n");
        goto done;
    }
    size_t pos_scratch_bytes = 0;
    if (!checked_bytes_i64(pos_scratch_n, sizeof(int32_t), &pos_scratch_bytes)) {
        fprintf(stderr, "ERROR: position scratch allocation size overflow\n");
        goto done;
    }
    pos_scratch = (int32_t *)malloc(pos_scratch_bytes);

    int64_t logits_floats = 0;
    size_t logits_bytes = 0;
    if (!checked_mul_i64(n_vocab, n_tokens, &logits_floats)
            || !checked_bytes_i64(logits_floats, sizeof(float), &logits_bytes)) {
        fprintf(stderr, "ERROR: logits buffer size overflow\n");
        goto done;
    }
    logits = (float *)malloc(logits_bytes);
    if (!scratch || !pos_scratch || !logits) {
        fprintf(stderr, "ERROR: OOM allocating forward buffers\n");
        goto done;
    }

    if (!lc_model_forward_q(model.embd, n_vocab, n_embd, n_ff, n_layer, n_tokens,
                            n_head, n_head_kv, tokens, pos, model.layers,
                            model.output_norm, model.output,
                            rope_freq_base, rms_eps,
                            scratch, pos_scratch, logits)) {
        fprintf(stderr, "ERROR: lc_model_forward_q failed\n");
        goto done;
    }
    for (int64_t i = 0; i < logits_floats; i++) {
        if (!isfinite(logits[i])) {
            fprintf(stderr, "ERROR: non-finite logit at index %lld\n",
                    (long long)i);
            goto done;
        }
    }

    /* argmax of the LAST token position. */
    const float *last = logits + (n_tokens - 1) * n_vocab;
    int64_t argmax = 0;
    float best = last[0];
    for (int64_t i = 1; i < n_vocab; i++) {
        if (last[i] > best) {
            best = last[i];
            argmax = i;
        }
    }
    printf("FORWARD_OK argmax=%lld\n", (long long)argmax);

    /* full last-position logit row */
    fputs("LOGITS:", stdout);
    for (int64_t i = 0; i < n_vocab; i++) {
        printf(" %.6g", last[i]);
    }
    putchar('\n');

    rc = 0;

done:
    free(logits);
    free(pos_scratch);
    free(scratch);
    free(pos);
    free(layers);
    free(arena);
    free(tinfos);
    free(kvs);
    free(base);
    free(tokens);
    return rc;
}
