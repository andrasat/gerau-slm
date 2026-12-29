/* test_model.c — C test suite for the dense Transformer LM engine and the
 * byte / byte-BPE tokenizer core (Step 5b).
 *
 * Built with -fsanitize=address,undefined -Wall -Wextra -Werror.
 * Assertions are explicit (not <assert.h>) so they remain active under any
 * optimization/NDEBUG setting.
 */
#include "slm_bpe.h"
#include "slm_model.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);              \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
            g_failures++;                                                     \
        }                                                                     \
    } while (0)

/* ------------------------------------------------------------------------- */
/* Little-endian helpers & deterministic PRNG                                 */
/* ------------------------------------------------------------------------- */

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_i32_le(uint8_t *p, int32_t v) {
    put_u32_le(p, (uint32_t)v);
}

static void put_f32_le(uint8_t *p, float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    put_u32_le(p, u);
}

static uint8_t *dup_bytes(const uint8_t *src, size_t n) {
    uint8_t *dst = (uint8_t *)malloc(n ? n : 1u);
    if (dst != NULL && n > 0) {
        memcpy(dst, src, n);
    }
    return dst;
}

static uint32_t g_rng = 1u;

static void rng_reset(uint32_t seed) {
    g_rng = seed;
}

static uint32_t rng_next(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float rng_range(float lo, float hi) {
    float u = (float)(rng_next() >> 8) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static double max_abs_diff_f32(const float *a, const float *b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

/* ------------------------------------------------------------------------- */
/* Tiny SLM1 dense model blob builder                                         */
/* ------------------------------------------------------------------------- */

#define TINY_N_LAYERS 2
#define TINY_D_MODEL 8
#define TINY_N_HEADS 2
#define TINY_HEAD_DIM 4
#define TINY_FFN_HIDDEN 16
#define TINY_VOCAB 16
#define TINY_CTX 8
#define TINY_EOS 2

_Static_assert(TINY_D_MODEL == TINY_N_HEADS * TINY_HEAD_DIM,
               "tiny model geometry must satisfy d_model == n_heads * head_dim");

static size_t dense_payload_floats(int n_layers, int d_model, int ffn_hidden,
                                   int vocab_size) {
    size_t d = (size_t)d_model;
    size_t f = (size_t)ffn_hidden;
    size_t per_layer = 4u * d * d + 2u * d + 2u * d * f;
    return (size_t)vocab_size * d + (size_t)n_layers * per_layer + d;
}

static uint8_t *build_dense_blob(int n_layers, int d_model, int n_heads,
                                 int head_dim, int ffn_hidden, int vocab_size,
                                 int ctx, int eos_id, size_t *out_bytes) {
    size_t n_floats = dense_payload_floats(n_layers, d_model, ffn_hidden, vocab_size);
    size_t bytes = 64u + 4u * n_floats;
    uint8_t *blob = (uint8_t *)calloc(1, bytes);
    float *payload = (float *)malloc(n_floats * sizeof(float));
    if (blob == NULL || payload == NULL) {
        free(blob);
        free(payload);
        return NULL;
    }

    memcpy(blob, "SLM1", 4);
    put_u32_le(blob + 4, 1u);
    put_u32_le(blob + 8, 0u);
    put_i32_le(blob + 12, n_layers);
    put_i32_le(blob + 16, d_model);
    put_i32_le(blob + 20, n_heads);
    put_i32_le(blob + 24, head_dim);
    put_i32_le(blob + 28, ffn_hidden);
    put_i32_le(blob + 32, vocab_size);
    put_i32_le(blob + 36, ctx);
    put_i32_le(blob + 40, eos_id);
    put_f32_le(blob + 44, 1e-6f);
    put_f32_le(blob + 48, 10000.0f);

    rng_reset(0xC0FFEEu ^ (uint32_t)(n_layers * 131 + d_model * 17 + vocab_size));
    size_t idx = 0;
    for (size_t i = 0; i < (size_t)vocab_size * (size_t)d_model; ++i) {
        payload[idx++] = rng_range(-0.4f, 0.4f);
    }
    for (int layer = 0; layer < n_layers; ++layer) {
        for (int i = 0; i < d_model; ++i) {
            payload[idx++] = rng_range(0.8f, 1.2f); /* norm1 */
        }
        for (int m = 0; m < 4; ++m) {
            for (size_t i = 0; i < (size_t)d_model * (size_t)d_model; ++i) {
                payload[idx++] = rng_range(-0.25f, 0.25f);
            }
        }
        for (int i = 0; i < d_model; ++i) {
            payload[idx++] = rng_range(0.8f, 1.2f); /* norm2 */
        }
        for (size_t i = 0; i < (size_t)ffn_hidden * (size_t)d_model; ++i) {
            payload[idx++] = rng_range(-0.25f, 0.25f); /* w_up */
        }
        for (size_t i = 0; i < (size_t)d_model * (size_t)ffn_hidden; ++i) {
            payload[idx++] = rng_range(-0.25f, 0.25f); /* w_down */
        }
    }
    for (int i = 0; i < d_model; ++i) {
        payload[idx++] = rng_range(0.8f, 1.2f); /* norm_f */
    }
    if (idx != n_floats) {
        free(blob);
        free(payload);
        return NULL;
    }
    memcpy(blob + 64, payload, n_floats * sizeof(float));
    free(payload);
    if (out_bytes != NULL) {
        *out_bytes = bytes;
    }
    return blob;
}

/* ------------------------------------------------------------------------- */
/* SLM1 header validation                                                     */
/* ------------------------------------------------------------------------- */

static void test_dense_parse_header(void) {
    size_t bytes = 0;
    uint8_t *blob = build_dense_blob(TINY_N_LAYERS, TINY_D_MODEL, TINY_N_HEADS,
                                     TINY_HEAD_DIM, TINY_FFN_HIDDEN, TINY_VOCAB,
                                     TINY_CTX, TINY_EOS, &bytes);
    CHECK(blob != NULL, "failed to allocate dense test blob");
    if (blob == NULL) {
        return;
    }

    SlmDenseConfig cfg;
    size_t off = 0;
    memset(&cfg, 0, sizeof(cfg));
    int rc = slm_dense_parse_header(blob, bytes, &cfg, &off);
    CHECK(rc == 0, "valid dense header rejected rc=%d", rc);
    if (rc == 0) {
        CHECK(off == 64u, "data offset=%zu expect 64", off);
        CHECK(cfg.n_layers == TINY_N_LAYERS, "n_layers=%d", (int)cfg.n_layers);
        CHECK(cfg.d_model == TINY_D_MODEL, "d_model=%d", (int)cfg.d_model);
        CHECK(cfg.n_heads == TINY_N_HEADS, "n_heads=%d", (int)cfg.n_heads);
        CHECK(cfg.head_dim == TINY_HEAD_DIM, "head_dim=%d", (int)cfg.head_dim);
        CHECK(cfg.ffn_hidden == TINY_FFN_HIDDEN, "ffn_hidden=%d", (int)cfg.ffn_hidden);
        CHECK(cfg.vocab_size == TINY_VOCAB, "vocab_size=%d", (int)cfg.vocab_size);
        CHECK(cfg.context_length == TINY_CTX, "context_length=%d", (int)cfg.context_length);
        CHECK(cfg.eos_id == TINY_EOS, "eos_id=%d", (int)cfg.eos_id);
        CHECK(fabsf(cfg.rms_eps - 1e-6f) < 1e-12f, "rms_eps=%g", (double)cfg.rms_eps);
        CHECK(fabsf(cfg.rope_theta - 10000.0f) < 1e-3f, "rope_theta=%g",
              (double)cfg.rope_theta);

        size_t kv = slm_dense_kv_floats(&cfg);
        size_t expect_kv = (size_t)TINY_N_LAYERS * (size_t)TINY_N_HEADS *
                           (size_t)TINY_CTX * (size_t)TINY_HEAD_DIM;
        CHECK(kv == expect_kv, "kv_floats=%zu expect %zu", kv, expect_kv);
        size_t sc = slm_dense_scratch_floats(&cfg);
        size_t expect_sc = 5u * (size_t)TINY_D_MODEL + (size_t)TINY_CTX +
                           (size_t)TINY_FFN_HIDDEN;
        CHECK(sc == expect_sc, "scratch_floats=%zu expect %zu", sc, expect_sc);
        CHECK(slm_dense_kv_floats(NULL) == 0u, "kv_floats(NULL) != 0");
        CHECK(slm_dense_scratch_floats(NULL) == 0u, "scratch_floats(NULL) != 0");
    }

    /* NULL argument rejection. */
    CHECK(slm_dense_parse_header(NULL, bytes, &cfg, &off) < 0,
          "NULL blob accepted");
    CHECK(slm_dense_parse_header(blob, bytes, NULL, &off) < 0,
          "NULL out_cfg accepted");
    CHECK(slm_dense_parse_header(blob, bytes, &cfg, NULL) < 0,
          "NULL out_data_offset accepted");

    /* Truncated header / payload / wrong total size. */
    CHECK(slm_dense_parse_header(blob, 0u, &cfg, &off) < 0,
          "zero-length blob accepted");
    CHECK(slm_dense_parse_header(blob, 63u, &cfg, &off) < 0,
          "63-byte blob accepted");
    CHECK(slm_dense_parse_header(blob, 64u, &cfg, &off) < 0,
          "header-only blob accepted");
    CHECK(slm_dense_parse_header(blob, bytes - 1u, &cfg, &off) < 0,
          "payload-minus-one blob accepted");

    uint8_t *longer = (uint8_t *)calloc(1, bytes + 4u);
    CHECK(longer != NULL, "alloc failed");
    if (longer != NULL) {
        memcpy(longer, blob, bytes);
        CHECK(slm_dense_parse_header(longer, bytes + 4u, &cfg, &off) < 0,
              "oversized blob accepted");
        free(longer);
    }

    uint8_t *m = NULL;

    /* Bad magic. */
    m = dup_bytes(blob, bytes);
    m[0] = (uint8_t)'X';
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0, "bad magic accepted");
    free(m);

    /* Bad version. */
    m = dup_bytes(blob, bytes);
    put_u32_le(m + 4, 2u);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0, "bad version accepted");
    free(m);
    m = dup_bytes(blob, bytes);
    put_u32_le(m + 4, 0u);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0, "version 0 accepted");
    free(m);

    /* Bad flags. */
    m = dup_bytes(blob, bytes);
    put_u32_le(m + 8, 1u);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0, "bad flags accepted");
    free(m);

    /* Non-zero reserved fields. */
    for (size_t roff = 52u; roff <= 60u; roff += 4u) {
        m = dup_bytes(blob, bytes);
        put_u32_le(m + roff, 1u);
        CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0,
              "non-zero reserved at %zu accepted", roff);
        free(m);
    }

    /* Odd head_dim (2 * 3 == 6 keeps the product invariant). */
    m = dup_bytes(blob, bytes);
    put_i32_le(m + 16, 6);
    put_i32_le(m + 20, 2);
    put_i32_le(m + 24, 3);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0,
          "odd head_dim accepted");
    free(m);

    /* n_heads * head_dim != d_model. */
    m = dup_bytes(blob, bytes);
    put_i32_le(m + 24, 6);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0,
          "head geometry mismatch accepted");
    free(m);

    /* Bad eos_id: negative and equal to vocab_size. */
    m = dup_bytes(blob, bytes);
    put_i32_le(m + 40, -1);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0,
          "negative eos_id accepted");
    free(m);
    m = dup_bytes(blob, bytes);
    put_i32_le(m + 40, TINY_VOCAB);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0,
          "out-of-range eos_id accepted");
    free(m);

    /* Zero geometry. */
    m = dup_bytes(blob, bytes);
    put_i32_le(m + 12, 0);
    CHECK(slm_dense_parse_header(m, bytes, &cfg, &off) < 0,
          "n_layers=0 accepted");
    free(m);

    free(blob);
}

/* Reviewer Finding 3: an unaligned SLM1 blob parses via byte reads, while
 * forward/prefill/generate reject the misaligned payload with -2 (no UB). */
static void test_dense_unaligned_blob(void) {
    size_t bytes = 0;
    uint8_t *blob = build_dense_blob(TINY_N_LAYERS, TINY_D_MODEL, TINY_N_HEADS,
                                     TINY_HEAD_DIM, TINY_FFN_HIDDEN, TINY_VOCAB,
                                     TINY_CTX, TINY_EOS, &bytes);
    uint8_t *buf = NULL;
    float *kv_k = NULL;
    float *kv_v = NULL;
    float *scratch = NULL;
    float *logits = NULL;
    double *work = NULL;
    int32_t *out = NULL;

    CHECK(blob != NULL, "failed to allocate dense test blob");
    if (blob == NULL) {
        return;
    }
    buf = (uint8_t *)calloc(1, bytes + 1u);
    CHECK(buf != NULL, "failed to allocate unaligned buffer");
    if (buf == NULL) {
        free(blob);
        return;
    }
    memcpy(buf + 1, blob, bytes);
    free(blob);
    uint8_t *unaligned = buf + 1;

    SlmDenseConfig cfg;
    size_t off = 0;
    memset(&cfg, 0, sizeof(cfg));
    int rc = slm_dense_parse_header(unaligned, bytes, &cfg, &off);
    CHECK(rc == 0, "unaligned dense header rejected rc=%d", rc);
    CHECK(off == 64u, "unaligned data offset=%zu expect 64", off);

    if (rc == 0) {
        size_t kv_n = slm_dense_kv_floats(&cfg);
        size_t sc_n = slm_dense_scratch_floats(&cfg);
        kv_k = (float *)calloc(kv_n, sizeof(float));
        kv_v = (float *)calloc(kv_n, sizeof(float));
        scratch = (float *)calloc(sc_n, sizeof(float));
        logits = (float *)calloc(TINY_VOCAB, sizeof(float));
        work = (double *)calloc(TINY_VOCAB, sizeof(double));
        out = (int32_t *)calloc(TINY_CTX, sizeof(int32_t));
        CHECK(kv_k && kv_v && scratch && logits && work && out,
              "unaligned forward buffer allocation failed");
        if (kv_k && kv_v && scratch && logits && work && out) {
            rc = slm_dense_forward_token_f32(unaligned, bytes, 0, 0, kv_k, kv_v,
                                             scratch, logits);
            CHECK(rc == -2, "unaligned forward rc=%d expect -2", rc);

            int32_t prompt[2] = {1, 3};
            rc = slm_dense_prefill_f32(unaligned, bytes, prompt, 2, kv_k, kv_v,
                                       scratch, logits);
            CHECK(rc == -2, "unaligned prefill rc=%d expect -2", rc);

            int out_len = -1;
            uint64_t rng = 1;
            rc = slm_dense_generate_f32(unaligned, bytes, prompt, 2, 0, 0.0f,
                                        TINY_EOS, &rng, kv_k, kv_v, scratch,
                                        logits, work, out, &out_len);
            CHECK(rc == -2, "unaligned generate max_new=0 rc=%d expect -2", rc);
            rc = slm_dense_generate_f32(unaligned, bytes, prompt, 2, 2, 0.0f,
                                        TINY_EOS, &rng, kv_k, kv_v, scratch,
                                        logits, work, out, &out_len);
            CHECK(rc == -2, "unaligned generate max_new=2 rc=%d expect -2", rc);
        }
    }

    free(kv_k);
    free(kv_v);
    free(scratch);
    free(logits);
    free(work);
    free(out);
    free(buf);
}

/* Reviewer Finding 5: INT32_MAX header geometry must be rejected cleanly
 * without signed/unsigned integer overflow in payload or KV sizing. */
static void test_dense_header_overflow(void) {
    size_t bytes = 0;
    uint8_t *blob = build_dense_blob(TINY_N_LAYERS, TINY_D_MODEL, TINY_N_HEADS,
                                     TINY_HEAD_DIM, TINY_FFN_HIDDEN, TINY_VOCAB,
                                     TINY_CTX, TINY_EOS, &bytes);
    CHECK(blob != NULL, "failed to allocate dense test blob");
    if (blob == NULL) {
        return;
    }

    SlmDenseConfig cfg;
    size_t off = 0;

    /* n_layers = INT32_MAX, d_model = 65536, context_length = INT32_MAX. */
    uint8_t *m = dup_bytes(blob, bytes);
    CHECK(m != NULL, "alloc failed");
    if (m != NULL) {
        put_i32_le(m + 12, INT32_MAX);
        put_i32_le(m + 16, 65536);
        put_i32_le(m + 20, 32768);
        put_i32_le(m + 24, 2);
        put_i32_le(m + 28, 65536);
        put_i32_le(m + 32, TINY_VOCAB);
        put_i32_le(m + 36, INT32_MAX);
        put_i32_le(m + 40, TINY_EOS);
        int rc = slm_dense_parse_header(m, bytes, &cfg, &off);
        CHECK(rc != 0, "overflowing payload header accepted rc=%d", rc);
        free(m);
    }

    /* Tiny d_model but huge n_layers/context_length: payload count fits size_t
     * while KV float count overflows; parse must still reject cleanly. */
    m = dup_bytes(blob, bytes);
    CHECK(m != NULL, "alloc failed");
    if (m != NULL) {
        put_i32_le(m + 12, INT32_MAX);
        put_i32_le(m + 36, INT32_MAX);
        int rc = slm_dense_parse_header(m, bytes, &cfg, &off);
        CHECK(rc != 0, "overflowing KV header accepted rc=%d", rc);
        free(m);
    }

    /* Direct KV sizing overflow must saturate to 0 rather than wrap. */
    SlmDenseConfig huge;
    memset(&huge, 0, sizeof(huge));
    huge.n_layers = INT32_MAX;
    huge.d_model = TINY_D_MODEL;
    huge.n_heads = TINY_N_HEADS;
    huge.head_dim = TINY_HEAD_DIM;
    huge.ffn_hidden = TINY_FFN_HIDDEN;
    huge.vocab_size = TINY_VOCAB;
    huge.context_length = INT32_MAX;
    CHECK(slm_dense_kv_floats(&huge) == 0u,
          "overflowing kv_floats=%zu expect 0", slm_dense_kv_floats(&huge));

    free(blob);
}

/* ------------------------------------------------------------------------- */
/* Dense forward / prefill                                                    */
/* ------------------------------------------------------------------------- */

static void test_dense_forward_prefill(void) {
    size_t bytes = 0;
    uint8_t *blob = build_dense_blob(TINY_N_LAYERS, TINY_D_MODEL, TINY_N_HEADS,
                                     TINY_HEAD_DIM, TINY_FFN_HIDDEN, TINY_VOCAB,
                                     TINY_CTX, TINY_EOS, &bytes);
    CHECK(blob != NULL, "failed to allocate dense test blob");
    if (blob == NULL) {
        return;
    }

    SlmDenseConfig cfg;
    size_t off = 0;
    CHECK(slm_dense_parse_header(blob, bytes, &cfg, &off) == 0, "header parse failed");
    size_t kv_n = slm_dense_kv_floats(&cfg);
    size_t sc_n = slm_dense_scratch_floats(&cfg);

    float *kv_k = (float *)calloc(kv_n, sizeof(float));
    float *kv_v = (float *)calloc(kv_n, sizeof(float));
    float *kv_k2 = (float *)calloc(kv_n, sizeof(float));
    float *kv_v2 = (float *)calloc(kv_n, sizeof(float));
    float *scratch = (float *)calloc(sc_n, sizeof(float));
    float *logits = (float *)calloc(TINY_VOCAB, sizeof(float));
    float *last = (float *)calloc(TINY_VOCAB, sizeof(float));
    float seq_logits[3][TINY_VOCAB];
    CHECK(kv_k && kv_v && kv_k2 && kv_v2 && scratch && logits && last,
          "forward buffer allocation failed");
    if (!(kv_k && kv_v && kv_k2 && kv_v2 && scratch && logits && last)) {
        goto cleanup;
    }

    /* Out-of-range token / position rejection. */
    CHECK(slm_dense_forward_token_f32(blob, bytes, -1, 0, kv_k, kv_v, scratch,
                                      logits) < 0,
          "negative token_id accepted");
    CHECK(slm_dense_forward_token_f32(blob, bytes, TINY_VOCAB, 0, kv_k, kv_v,
                                      scratch, logits) < 0,
          "out-of-range token_id accepted");
    CHECK(slm_dense_forward_token_f32(blob, bytes, 0, -1, kv_k, kv_v, scratch,
                                      logits) < 0,
          "negative pos accepted");
    CHECK(slm_dense_forward_token_f32(blob, bytes, 0, TINY_CTX, kv_k, kv_v,
                                      scratch, logits) < 0,
          "pos == context_length accepted");
    CHECK(slm_dense_forward_token_f32(NULL, bytes, 0, 0, kv_k, kv_v, scratch,
                                      logits) < 0,
          "NULL blob forward accepted");
    CHECK(slm_dense_forward_token_f32(blob, bytes, 0, 0, NULL, kv_v, scratch,
                                      logits) < 0,
          "NULL kv_k forward accepted");
    CHECK(slm_dense_forward_token_f32(blob, bytes, 0, 0, kv_k, kv_v, scratch,
                                      NULL) < 0,
          "NULL logits forward accepted");

    /* Sequential forward over a prompt; every logit must be finite. */
    int32_t prompt[3] = {1, 5, 3};
    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    for (int pos = 0; pos < 3; ++pos) {
        int rc = slm_dense_forward_token_f32(blob, bytes, prompt[pos], pos,
                                             kv_k, kv_v, scratch, seq_logits[pos]);
        CHECK(rc == 0, "forward pos=%d rc=%d", pos, rc);
        for (int i = 0; i < TINY_VOCAB; ++i) {
            CHECK(isfinite(seq_logits[pos][i]),
                  "forward pos=%d logit[%d] non-finite", pos, i);
        }
    }

    /* Prefill must match sequential forward exactly (same code path). */
    int rc = slm_dense_prefill_f32(blob, bytes, prompt, 3, kv_k2, kv_v2,
                                   scratch, last);
    CHECK(rc == 0, "prefill rc=%d", rc);
    for (int i = 0; i < TINY_VOCAB; ++i) {
        CHECK(isfinite(last[i]), "prefill logit[%d] non-finite", i);
    }
    double dlog = max_abs_diff_f32(last, seq_logits[2], TINY_VOCAB);
    CHECK(dlog < 1e-6, "prefill vs sequential logits diff=%g", dlog);
    double dkvk = max_abs_diff_f32(kv_k2, kv_k, kv_n);
    double dkvv = max_abs_diff_f32(kv_v2, kv_v, kv_n);
    CHECK(dkvk < 1e-6, "prefill vs sequential kv_k diff=%g", dkvk);
    CHECK(dkvv < 1e-6, "prefill vs sequential kv_v diff=%g", dkvv);

    /* Prefill rejections. */
    CHECK(slm_dense_prefill_f32(blob, bytes, prompt, 0, kv_k2, kv_v2, scratch,
                                last) < 0,
          "prompt_len=0 accepted");
    CHECK(slm_dense_prefill_f32(blob, bytes, prompt, TINY_CTX + 1, kv_k2, kv_v2,
                                scratch, last) < 0,
          "prompt_len > context_length accepted");
    int32_t bad_prompt[2] = {1, TINY_VOCAB};
    CHECK(slm_dense_prefill_f32(blob, bytes, bad_prompt, 2, kv_k2, kv_v2,
                                scratch, last) < 0,
          "out-of-range prompt token accepted");
    CHECK(slm_dense_prefill_f32(blob, bytes, NULL, 3, kv_k2, kv_v2, scratch,
                                last) < 0,
          "NULL prompt accepted");
    CHECK(slm_dense_prefill_f32(blob, bytes, prompt, 3, kv_k2, kv_v2, scratch,
                                NULL) < 0,
          "NULL out_last_logits accepted");
    CHECK(slm_dense_prefill_f32(blob, bytes - 1u, prompt, 3, kv_k2, kv_v2,
                                scratch, last) < 0,
          "truncated blob prefill accepted");

cleanup:
    free(kv_k);
    free(kv_v);
    free(kv_k2);
    free(kv_v2);
    free(scratch);
    free(logits);
    free(last);
    free(blob);
}

/* ------------------------------------------------------------------------- */
/* Sampling                                                                   */
/* ------------------------------------------------------------------------- */

static void test_sample_next_token(void) {
    float logits[4] = {-2.0f, 0.5f, 3.5f, 1.0f};
    double work[4];
    uint64_t rng = 42;

    CHECK(slm_sample_next_token(NULL, 4, 0.0f, &rng, work) < 0,
          "NULL logits accepted");
    CHECK(slm_sample_next_token(logits, 0, 0.0f, &rng, work) < 0,
          "vocab_size=0 accepted");
    CHECK(slm_sample_next_token(logits, -3, 0.0f, &rng, work) < 0,
          "negative vocab_size accepted");
    CHECK(slm_sample_next_token(logits, 4, 1.0f, NULL, work) < 0,
          "NULL rng accepted for sampling");
    CHECK(slm_sample_next_token(logits, 4, 1.0f, &rng, NULL) < 0,
          "NULL work_probs accepted for sampling");
    CHECK(slm_sample_next_token(logits, 4, INFINITY, &rng, work) < 0,
          "infinite temperature accepted");
    CHECK(slm_sample_next_token(logits, 4, NAN, &rng, work) < 0,
          "NaN temperature accepted");

    /* Greedy argmax; temperature <= 0 selects greedy. */
    CHECK(slm_sample_next_token(logits, 4, 0.0f, &rng, work) == 2,
          "greedy argmax != 2");
    CHECK(slm_sample_next_token(logits, 4, -1.0f, &rng, work) == 2,
          "negative temperature did not select greedy argmax");

    /* Greedy tie-breaking picks the lowest index. */
    float tie[4] = {1.0f, 3.0f, 3.0f, 2.0f};
    CHECK(slm_sample_next_token(tie, 4, 0.0f, &rng, work) == 1,
          "greedy tie did not pick lowest index");
    float single[1] = {-5.0f};
    CHECK(slm_sample_next_token(single, 1, 0.0f, &rng, work) == 0,
          "single-token vocab did not return 0");

    /* Temperature sampling: range, softmax concentration, work_probs sum. */
    int counts[4] = {0, 0, 0, 0};
    rng = 42;
    for (int i = 0; i < 2000; ++i) {
        int32_t tok = slm_sample_next_token(logits, 4, 1.0f, &rng, work);
        if (tok < 0 || tok >= 4) {
            CHECK(0, "sampled token out of range: %d", (int)tok);
            break;
        }
        counts[tok]++;
    }
    double wsum = work[0] + work[1] + work[2] + work[3];
    CHECK(fabs(wsum - 1.0) < 1e-9, "work_probs sum=%g", wsum);
    double probs[4];
    double psum = 0.0;
    for (int i = 0; i < 4; ++i) {
        probs[i] = exp((double)logits[i] - 3.5);
        psum += probs[i];
    }
    for (int i = 0; i < 4; ++i) {
        probs[i] /= psum;
        double freq = (double)counts[i] / 2000.0;
        CHECK(fabs(freq - probs[i]) < 0.05,
              "sampling freq[%d]=%g expect ~%g", i, freq, probs[i]);
    }

    /* Zero RNG state is coerced to a non-zero state. */
    rng = 0;
    int32_t ztok = slm_sample_next_token(logits, 4, 1.0f, &rng, work);
    CHECK(ztok >= 0 && ztok < 4, "zero-rng sample=%d", (int)ztok);
    CHECK(rng != 0, "zero rng state left at zero");
}

/* ------------------------------------------------------------------------- */
/* Dense generation                                                           */
/* ------------------------------------------------------------------------- */

static void test_dense_generate(void) {
    size_t bytes = 0;
    uint8_t *blob = build_dense_blob(TINY_N_LAYERS, TINY_D_MODEL, TINY_N_HEADS,
                                     TINY_HEAD_DIM, TINY_FFN_HIDDEN, TINY_VOCAB,
                                     TINY_CTX, TINY_EOS, &bytes);
    CHECK(blob != NULL, "failed to allocate dense test blob");
    if (blob == NULL) {
        return;
    }

    SlmDenseConfig cfg;
    size_t off = 0;
    CHECK(slm_dense_parse_header(blob, bytes, &cfg, &off) == 0, "header parse failed");
    size_t kv_n = slm_dense_kv_floats(&cfg);
    size_t sc_n = slm_dense_scratch_floats(&cfg);

    float *kv_k = (float *)calloc(kv_n, sizeof(float));
    float *kv_v = (float *)calloc(kv_n, sizeof(float));
    float *scratch = (float *)calloc(sc_n, sizeof(float));
    float *logits = (float *)calloc(TINY_VOCAB, sizeof(float));
    double *work = (double *)calloc(TINY_VOCAB, sizeof(double));
    int32_t *out = (int32_t *)calloc(TINY_CTX, sizeof(int32_t));
    CHECK(kv_k && kv_v && scratch && logits && work && out,
          "generate buffer allocation failed");
    if (!(kv_k && kv_v && scratch && logits && work && out)) {
        goto cleanup;
    }

    int32_t prompt[2] = {1, 3};
    int out_len = -1;
    uint64_t rng = 1;
    int rc;

    /* Argument rejection. */
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 2, 2, 0.0f, TINY_EOS, &rng,
                                 kv_k, kv_v, scratch, logits, work, out,
                                 NULL) < 0,
          "NULL out_len accepted");
    CHECK(slm_dense_generate_f32(blob, bytes, NULL, 2, 2, 0.0f, TINY_EOS, &rng,
                                 kv_k, kv_v, scratch, logits, work, out,
                                 &out_len) < 0,
          "NULL prompt accepted");
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 0, 2, 0.0f, TINY_EOS,
                                 &rng, kv_k, kv_v, scratch, logits, work, out,
                                 &out_len) < 0,
          "prompt_len=0 accepted");
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 2, -1, 0.0f, TINY_EOS,
                                 &rng, kv_k, kv_v, scratch, logits, work, out,
                                 &out_len) < 0,
          "negative max_new_tokens accepted");
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 2, TINY_CTX - 1, 0.0f,
                                 TINY_EOS, &rng, kv_k, kv_v, scratch, logits,
                                 work, out, &out_len) < 0,
          "prompt_len + max_new_tokens > context_length accepted");
    int32_t bad_prompt[2] = {1, TINY_VOCAB};
    CHECK(slm_dense_generate_f32(blob, bytes, bad_prompt, 2, 2, 0.0f, TINY_EOS,
                                 &rng, kv_k, kv_v, scratch, logits, work, out,
                                 &out_len) < 0,
          "out-of-range prompt token accepted");
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 2, 2, 1.0f, TINY_EOS, NULL,
                                 kv_k, kv_v, scratch, logits, work, out,
                                 &out_len) < 0,
          "NULL rng accepted for temperature sampling");
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 2, 2, 1.0f, TINY_EOS,
                                 &rng, kv_k, kv_v, scratch, logits, NULL, out,
                                 &out_len) < 0,
          "NULL work_probs accepted for temperature sampling");
    CHECK(slm_dense_generate_f32(blob, bytes, prompt, 2, 2, 0.0f, TINY_EOS,
                                 &rng, kv_k, kv_v, scratch, logits, work, NULL,
                                 &out_len) < 0,
          "NULL out_tokens accepted");

    /* max_new_tokens == 0 echoes the prompt only. */
    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    out_len = -1;
    rc = slm_dense_generate_f32(blob, bytes, prompt, 2, 0, 0.0f, TINY_EOS, &rng,
                                kv_k, kv_v, scratch, logits, work, out, &out_len);
    CHECK(rc == 0, "generate max_new=0 rc=%d", rc);
    CHECK(out_len == 2, "generate max_new=0 out_len=%d expect 2", out_len);
    CHECK(out[0] == 1 && out[1] == 3, "generate max_new=0 prompt not echoed");

    /* Determine the greedy first token from prefill logits. */
    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    rc = slm_dense_prefill_f32(blob, bytes, prompt, 2, kv_k, kv_v, scratch, logits);
    CHECK(rc == 0, "prefill for greedy token rc=%d", rc);
    uint64_t tmp_rng = 1;
    int32_t argmax = slm_sample_next_token(logits, TINY_VOCAB, 0.0f, &tmp_rng, work);
    CHECK(argmax >= 0 && argmax < TINY_VOCAB, "greedy argmax=%d", (int)argmax);

    /* eos_id stops immediately after the first generated token. */
    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    out_len = -1;
    rng = 1;
    rc = slm_dense_generate_f32(blob, bytes, prompt, 2, 5, 0.0f, argmax, &rng,
                                kv_k, kv_v, scratch, logits, work, out, &out_len);
    CHECK(rc == 0, "generate with eos rc=%d", rc);
    CHECK(out_len == 3, "generate eos stop out_len=%d expect 3", out_len);
    if (out_len == 3) {
        CHECK(out[0] == 1 && out[1] == 3, "eos stop prompt prefix mismatch");
        CHECK(out[2] == argmax, "eos stop token[2]=%d expect %d", (int)out[2],
              (int)argmax);
    }

    /* eos_id == -1 disables stopping and fills max_new_tokens. */
    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    out_len = -1;
    rng = 1;
    rc = slm_dense_generate_f32(blob, bytes, prompt, 2, 5, 0.0f, -1, &rng,
                                kv_k, kv_v, scratch, logits, work, out, &out_len);
    CHECK(rc == 0, "generate eos disabled rc=%d", rc);
    CHECK(out_len == 7, "generate eos disabled out_len=%d expect 7", out_len);
    if (out_len == 7) {
        CHECK(out[0] == 1 && out[1] == 3, "generate prompt prefix mismatch");
        CHECK(out[2] == argmax, "greedy first token=%d expect %d", (int)out[2],
              (int)argmax);
        for (int i = 2; i < 7; ++i) {
            CHECK(out[i] >= 0 && out[i] < TINY_VOCAB,
                  "generated token[%d]=%d out of range", i, (int)out[i]);
        }
    }

    /* Temperature sampling path: valid tokens, RNG advances, zero state works. */
    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    out_len = -1;
    rng = 42;
    rc = slm_dense_generate_f32(blob, bytes, prompt, 2, 4, 1.0f, -1, &rng,
                                kv_k, kv_v, scratch, logits, work, out, &out_len);
    CHECK(rc == 0, "generate sampled rc=%d", rc);
    CHECK(out_len == 6, "generate sampled out_len=%d expect 6", out_len);
    CHECK(rng != 42, "sampled generate did not advance rng");
    if (out_len == 6) {
        for (int i = 2; i < 6; ++i) {
            CHECK(out[i] >= 0 && out[i] < TINY_VOCAB,
                  "sampled token[%d]=%d out of range", i, (int)out[i]);
        }
    }

    memset(kv_k, 0, kv_n * sizeof(float));
    memset(kv_v, 0, kv_n * sizeof(float));
    out_len = -1;
    rng = 0;
    rc = slm_dense_generate_f32(blob, bytes, prompt, 2, 3, 1.0f, -1, &rng,
                                kv_k, kv_v, scratch, logits, work, out, &out_len);
    CHECK(rc == 0, "generate zero-seed rc=%d", rc);
    CHECK(out_len == 5, "generate zero-seed out_len=%d expect 5", out_len);
    CHECK(rng != 0, "zero-seed rng state stayed zero");

cleanup:
    free(kv_k);
    free(kv_v);
    free(scratch);
    free(logits);
    free(work);
    free(out);
    free(blob);
}

/* Non-finite temperatures must fail before touching out_tokens or KV buffers,
 * even when max_new_tokens is 0. */
static void test_dense_generate_nonfinite_temperature(void) {
    size_t bytes = 0;
    uint8_t *blob = build_dense_blob(TINY_N_LAYERS, TINY_D_MODEL, TINY_N_HEADS,
                                     TINY_HEAD_DIM, TINY_FFN_HIDDEN, TINY_VOCAB,
                                     TINY_CTX, TINY_EOS, &bytes);
    CHECK(blob != NULL, "failed to allocate dense test blob");
    if (blob == NULL) {
        return;
    }

    SlmDenseConfig cfg;
    size_t off = 0;
    CHECK(slm_dense_parse_header(blob, bytes, &cfg, &off) == 0, "header parse failed");
    size_t kv_n = slm_dense_kv_floats(&cfg);
    size_t sc_n = slm_dense_scratch_floats(&cfg);

    float *kv_k = (float *)calloc(kv_n, sizeof(float));
    float *kv_v = (float *)calloc(kv_n, sizeof(float));
    float *scratch = (float *)calloc(sc_n, sizeof(float));
    float *logits = (float *)calloc(TINY_VOCAB, sizeof(float));
    double *work = (double *)calloc(TINY_VOCAB, sizeof(double));
    int32_t *out = (int32_t *)calloc(TINY_CTX, sizeof(int32_t));
    CHECK(kv_k && kv_v && scratch && logits && work && out,
          "non-finite temperature buffer allocation failed");
    if (kv_k && kv_v && scratch && logits && work && out) {
        int32_t prompt[2] = {1, 3};
        const int32_t out_sentinel = 0x5A5A5A;
        const float kv_sentinel = 3.25f;
        const float temps[2] = {NAN, INFINITY};
        uint64_t rng = 7;

        for (int t = 0; t < 2; ++t) {
            for (int i = 0; i < TINY_CTX; ++i) {
                out[i] = out_sentinel;
            }
            for (size_t i = 0; i < kv_n; ++i) {
                kv_k[i] = kv_sentinel;
            }
            int out_len = -1;
            int rc = slm_dense_generate_f32(blob, bytes, prompt, 2, 0, temps[t],
                                            TINY_EOS, &rng, kv_k, kv_v,
                                            scratch, logits, work, out,
                                            &out_len);
            CHECK(rc == -1, "non-finite temperature case %d rc=%d expect -1", t,
                  rc);
            for (int i = 0; i < TINY_CTX; ++i) {
                CHECK(out[i] == out_sentinel,
                      "non-finite temperature case %d mutated out[%d]=%d", t, i,
                      (int)out[i]);
            }
            for (size_t i = 0; i < kv_n; ++i) {
                CHECK(kv_k[i] == kv_sentinel,
                      "non-finite temperature case %d mutated kv_k[%zu]", t, i);
            }
        }
    }

    free(kv_k);
    free(kv_v);
    free(scratch);
    free(logits);
    free(work);
    free(out);
    free(blob);
}

/* ------------------------------------------------------------------------- */
/* SLMT tokenizer fixtures                                                    */
/* ------------------------------------------------------------------------- */

static uint8_t *build_slmt_blob(const int32_t *merges, int n_merges,
                                size_t *out_bytes) {
    size_t bytes = 32u + 8u * (size_t)n_merges;
    uint8_t *blob = (uint8_t *)calloc(1, bytes);
    if (blob == NULL) {
        return NULL;
    }
    memcpy(blob, "SLMT", 4);
    put_u32_le(blob + 4, 1u);
    put_u32_le(blob + 8, (uint32_t)(259 + n_merges));
    put_u32_le(blob + 12, 256u);
    put_u32_le(blob + 16, 257u);
    put_u32_le(blob + 20, 258u);
    put_u32_le(blob + 24, (uint32_t)n_merges);
    put_u32_le(blob + 28, 0u);
    for (int i = 0; i < n_merges; ++i) {
        put_i32_le(blob + 32u + 8u * (size_t)i, merges[2 * i]);
        put_i32_le(blob + 32u + 8u * (size_t)i + 4u, merges[2 * i + 1]);
    }
    if (out_bytes != NULL) {
        *out_bytes = bytes;
    }
    return blob;
}

#define BPE_FIXTURE_CAP 64

typedef struct {
    SlmBpeTable tbl;
    uint64_t keys[BPE_FIXTURE_CAP];
    int32_t vals[BPE_FIXTURE_CAP];
} BpeFixture;

static int bpe_init_fixture(BpeFixture *fx, const uint8_t *blob, size_t bytes,
                            int32_t hash_cap) {
    return slm_bpe_init(&fx->tbl, blob, bytes, fx->keys, fx->vals, hash_cap);
}

/* Merges over ASCII letters (pairs are unique; all references point back):
 *   0: (97, 98)     -> 259 "ab"
 *   1: (259, 99)    -> 260 "abc"
 *   2: (100, 101)   -> 261 "de"
 *   3: (260, 261)   -> 262 "abcde"
 */
static const int32_t k_bpe_merges[8] = {97, 98, 259, 99, 100, 101, 260, 261};

static void check_merge_init_reject(const int32_t *merges, int n_merges,
                                    int32_t hash_cap, const char *label) {
    size_t bytes = 0;
    uint8_t *blob = build_slmt_blob(merges, n_merges, &bytes);
    CHECK(blob != NULL, "%s: alloc failed", label);
    if (blob == NULL) {
        return;
    }
    BpeFixture fx;
    int rc = bpe_init_fixture(&fx, blob, bytes, hash_cap);
    CHECK(rc == SLM_BPE_ERR_FORMAT, "%s: expected FORMAT got %d", label, rc);
    free(blob);
}

static void test_bpe_init(void) {
    size_t bpe_bytes = 0;
    uint8_t *bpe_blob = build_slmt_blob(k_bpe_merges, 4, &bpe_bytes);
    CHECK(bpe_blob != NULL, "failed to allocate SLMT blob");
    if (bpe_blob == NULL) {
        return;
    }

    BpeFixture fx;
    int rc = bpe_init_fixture(&fx, bpe_blob, bpe_bytes, 16);
    CHECK(rc == SLM_BPE_OK, "valid BPE init rc=%d", rc);
    if (rc == SLM_BPE_OK) {
        CHECK(fx.tbl.vocab_size == 263, "vocab_size=%d", (int)fx.tbl.vocab_size);
        CHECK(fx.tbl.pad_id == 256, "pad_id=%d", (int)fx.tbl.pad_id);
        CHECK(fx.tbl.bos_id == 257, "bos_id=%d", (int)fx.tbl.bos_id);
        CHECK(fx.tbl.eos_id == 258, "eos_id=%d", (int)fx.tbl.eos_id);
        CHECK(fx.tbl.n_merges == 4, "n_merges=%d", (int)fx.tbl.n_merges);
        CHECK(fx.tbl.hash_cap == 16, "hash_cap=%d", (int)fx.tbl.hash_cap);
        CHECK(fx.tbl.merges == (const int32_t *)(const void *)(bpe_blob + 32),
              "merges pointer does not point into blob payload");
        CHECK(fx.tbl.hash_keys == fx.keys, "hash_keys pointer not stored");
        CHECK(fx.tbl.hash_vals == fx.vals, "hash_vals pointer not stored");
    }
    CHECK(bpe_init_fixture(&fx, bpe_blob, bpe_bytes, 32) == SLM_BPE_OK,
          "hash_cap=32 init failed");
    CHECK(bpe_init_fixture(&fx, bpe_blob, bpe_bytes, 64) == SLM_BPE_OK,
          "hash_cap=64 init failed");

    /* Byte tokenizer: zero merges. */
    size_t byte_bytes = 0;
    uint8_t *byte_blob = build_slmt_blob(NULL, 0, &byte_bytes);
    CHECK(byte_blob != NULL, "failed to allocate byte SLMT blob");
    if (byte_blob != NULL) {
        CHECK(byte_bytes == 32u, "byte tokenizer bytes=%zu expect 32", byte_bytes);
        BpeFixture byte_fx;
        rc = bpe_init_fixture(&byte_fx, byte_blob, byte_bytes, 16);
        CHECK(rc == SLM_BPE_OK, "byte tokenizer init rc=%d", rc);
        CHECK(byte_fx.tbl.vocab_size == 259, "byte vocab_size=%d",
              (int)byte_fx.tbl.vocab_size);
        CHECK(byte_fx.tbl.n_merges == 0, "byte n_merges=%d",
              (int)byte_fx.tbl.n_merges);
    }

    /* NULL arguments. */
    CHECK(slm_bpe_init(NULL, bpe_blob, bpe_bytes, fx.keys, fx.vals, 16) ==
              SLM_BPE_ERR_ARG,
          "NULL tbl accepted");
    CHECK(slm_bpe_init(&fx.tbl, NULL, bpe_bytes, fx.keys, fx.vals, 16) ==
              SLM_BPE_ERR_ARG,
          "NULL blob accepted");
    CHECK(slm_bpe_init(&fx.tbl, bpe_blob, bpe_bytes, NULL, fx.vals, 16) ==
              SLM_BPE_ERR_ARG,
          "NULL hash_keys accepted");
    CHECK(slm_bpe_init(&fx.tbl, bpe_blob, bpe_bytes, fx.keys, NULL, 16) ==
              SLM_BPE_ERR_ARG,
          "NULL hash_vals accepted");

    /* Truncated header. */
    CHECK(bpe_init_fixture(&fx, bpe_blob, 31u, 16) == SLM_BPE_ERR_FORMAT,
          "truncated SLMT header accepted");

    uint8_t *m = NULL;

    /* Bad magic. */
    m = dup_bytes(bpe_blob, bpe_bytes);
    m[0] = (uint8_t)'X';
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "bad magic accepted");
    free(m);

    /* Bad version. */
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 4, 2u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "bad version accepted");
    free(m);

    /* Non-zero reserved field. */
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 28, 1u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "non-zero reserved accepted");
    free(m);

    /* vocab_size / n_merges consistency. */
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 8, 262u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "vocab_size/n_merges mismatch accepted");
    free(m);
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 8, 258u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "vocab_size < 259 accepted");
    free(m);

    /* Special ID fields. */
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 12, 255u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "bad pad_id accepted");
    free(m);
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 16, 256u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "bad bos_id accepted");
    free(m);
    m = dup_bytes(bpe_blob, bpe_bytes);
    put_u32_le(m + 20, 259u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes, 16) == SLM_BPE_ERR_FORMAT,
          "bad eos_id accepted");
    free(m);

    /* File size mismatch (too short / too long). */
    m = dup_bytes(bpe_blob, bpe_bytes - 8u);
    CHECK(bpe_init_fixture(&fx, m, bpe_bytes - 8u, 16) == SLM_BPE_ERR_FORMAT,
          "short payload accepted");
    free(m);
    m = (uint8_t *)calloc(1, bpe_bytes + 8u);
    CHECK(m != NULL, "alloc failed");
    if (m != NULL) {
        memcpy(m, bpe_blob, bpe_bytes);
        CHECK(bpe_init_fixture(&fx, m, bpe_bytes + 8u, 16) == SLM_BPE_ERR_FORMAT,
              "oversized payload accepted");
        free(m);
    }

    /* hash_cap validation: power of two >= 16 and >= 2*n_merges + 8. */
    CHECK(bpe_init_fixture(&fx, bpe_blob, bpe_bytes, 8) == SLM_BPE_ERR_FORMAT,
          "hash_cap=8 accepted");
    CHECK(bpe_init_fixture(&fx, bpe_blob, bpe_bytes, 15) == SLM_BPE_ERR_FORMAT,
          "non-power-of-two hash_cap=15 accepted");
    CHECK(bpe_init_fixture(&fx, bpe_blob, bpe_bytes, 24) == SLM_BPE_ERR_FORMAT,
          "non-power-of-two hash_cap=24 accepted");

    /* 12 merges needs hash_cap >= 2*12 + 8 == 32. */
    int32_t merges12[24] = {
        97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108,
        109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
    };
    size_t m12_bytes = 0;
    uint8_t *m12_blob = build_slmt_blob(merges12, 12, &m12_bytes);
    CHECK(m12_blob != NULL, "alloc failed");
    if (m12_blob != NULL) {
        CHECK(bpe_init_fixture(&fx, m12_blob, m12_bytes, 16) ==
                  SLM_BPE_ERR_FORMAT,
              "hash_cap below 2*n_merges+8 accepted");
        CHECK(bpe_init_fixture(&fx, m12_blob, m12_bytes, 32) == SLM_BPE_OK,
              "hash_cap=32 for 12 merges rejected");
        CHECK(bpe_init_fixture(&fx, m12_blob, m12_bytes, 64) == SLM_BPE_OK,
              "hash_cap=64 for 12 merges rejected");
        free(m12_blob);
    }

    /* Invalid merge definitions. */
    int32_t forward_ref[2] = {259, 97}; /* 259 is not < new_id 259 */
    check_merge_init_reject(forward_ref, 1, 16, "merge forward ref a");
    int32_t forward_ref_b[2] = {97, 259};
    check_merge_init_reject(forward_ref_b, 1, 16, "merge forward ref b");
    int32_t negative_merge[2] = {-1, 97};
    check_merge_init_reject(negative_merge, 1, 16, "merge negative id");
    int32_t special_merge[2] = {256, 97};
    check_merge_init_reject(special_merge, 1, 16, "merge references pad");
    int32_t special_merge_b[2] = {97, 258};
    check_merge_init_reject(special_merge_b, 1, 16, "merge references eos");
    int32_t dup_merges[4] = {97, 98, 97, 98};
    check_merge_init_reject(dup_merges, 2, 16, "duplicate merge pair");

    /* Unaligned blob pointer must be safe (byte reads only). */
    uint8_t *unaligned = (uint8_t *)calloc(1, bpe_bytes + 1u);
    CHECK(unaligned != NULL, "alloc failed");
    if (unaligned != NULL) {
        memcpy(unaligned + 1, bpe_blob, bpe_bytes);
        BpeFixture ufx;
        rc = slm_bpe_init(&ufx.tbl, unaligned + 1, bpe_bytes, ufx.keys,
                          ufx.vals, 16);
        CHECK(rc == SLM_BPE_OK, "unaligned blob init rc=%d", rc);
        int32_t ids[16];
        int32_t work[16];
        int out_len = -1;
        rc = slm_bpe_encode(&ufx.tbl, (const uint8_t *)"abcde", 5u, false, false,
                            ids, 16, &out_len, work, 16);
        CHECK(rc == SLM_BPE_OK, "unaligned blob encode rc=%d", rc);
        CHECK(out_len == 1 && ids[0] == 262,
              "unaligned blob encode out_len=%d id=%d", out_len,
              out_len > 0 ? (int)ids[0] : -1);
        free(unaligned);
    }

    free(bpe_blob);
    free(byte_blob);
}

/* ------------------------------------------------------------------------- */
/* BPE encode / decode                                                        */
/* ------------------------------------------------------------------------- */

static void check_encode(const SlmBpeTable *tbl, const char *text, bool add_bos,
                         bool add_eos, const int32_t *expect, int expect_len,
                         const char *label) {
    int32_t ids[128];
    int32_t work[128];
    int out_len = -1;
    int rc = slm_bpe_encode(tbl, (const uint8_t *)text, strlen(text), add_bos,
                            add_eos, ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK, "%s: encode rc=%d", label, rc);
    if (rc != SLM_BPE_OK) {
        return;
    }
    CHECK(out_len == expect_len, "%s: len=%d expect %d", label, out_len,
          expect_len);
    if (out_len == expect_len) {
        for (int i = 0; i < expect_len; ++i) {
            CHECK(ids[i] == expect[i], "%s: ids[%d]=%d expect %d", label, i,
                  (int)ids[i], (int)expect[i]);
        }
    }
}

static void check_roundtrip(const SlmBpeTable *tbl, const char *text,
                            bool add_bos, bool add_eos, const char *label) {
    int32_t ids[128];
    int32_t work[128];
    int out_len = -1;
    int rc = slm_bpe_encode(tbl, (const uint8_t *)text, strlen(text), add_bos,
                            add_eos, ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK, "%s: encode rc=%d", label, rc);
    if (rc != SLM_BPE_OK) {
        return;
    }
    uint8_t bytes_out[256];
    int32_t stack[128];
    size_t dec_len = 0;
    rc = slm_bpe_decode(tbl, ids, out_len, true, bytes_out, sizeof(bytes_out),
                        &dec_len, stack, 128);
    CHECK(rc == SLM_BPE_OK, "%s: decode rc=%d", label, rc);
    if (rc != SLM_BPE_OK) {
        return;
    }
    size_t text_len = strlen(text);
    CHECK(dec_len == text_len, "%s: decoded len=%zu expect %zu", label, dec_len,
          text_len);
    if (dec_len == text_len) {
        CHECK(memcmp(bytes_out, text, text_len) == 0, "%s: bytes mismatch", label);
    }
}

static void test_bpe_encode(void) {
    size_t bpe_bytes = 0;
    size_t byte_bytes = 0;
    uint8_t *bpe_blob = build_slmt_blob(k_bpe_merges, 4, &bpe_bytes);
    uint8_t *byte_blob = build_slmt_blob(NULL, 0, &byte_bytes);
    CHECK(bpe_blob != NULL && byte_blob != NULL, "failed to allocate SLMT blobs");
    if (bpe_blob == NULL || byte_blob == NULL) {
        free(bpe_blob);
        free(byte_blob);
        return;
    }
    BpeFixture bpe;
    BpeFixture byte_fx;
    CHECK(bpe_init_fixture(&bpe, bpe_blob, bpe_bytes, 16) == SLM_BPE_OK,
          "bpe init failed");
    CHECK(bpe_init_fixture(&byte_fx, byte_blob, byte_bytes, 16) == SLM_BPE_OK,
          "byte init failed");

    int32_t ids[128];
    int32_t work[128];
    int out_len = -1;
    int rc;

    /* Byte tokenizer: identity byte mapping. */
    const char *hello = "Hello, 123!\n";
    size_t hello_len = strlen(hello);
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)hello, hello_len, false,
                        false, ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK, "byte encode rc=%d", rc);
    CHECK(out_len == (int)hello_len, "byte encode len=%d expect %zu", out_len,
          hello_len);
    if (out_len == (int)hello_len) {
        for (size_t i = 0; i < hello_len; ++i) {
            CHECK(ids[i] == (int32_t)(uint8_t)hello[i],
                  "byte encode ids[%zu]=%d expect %d", i, (int)ids[i],
                  (int)(uint8_t)hello[i]);
        }
    }
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)hello, hello_len, true,
                        true, ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK, "byte encode bos/eos rc=%d", rc);
    CHECK(out_len == (int)hello_len + 2, "byte bos/eos len=%d", out_len);
    if (out_len == (int)hello_len + 2) {
        CHECK(ids[0] == 257 && ids[out_len - 1] == 258,
              "byte bos/eos wrappers wrong: %d .. %d", (int)ids[0],
              (int)ids[out_len - 1]);
    }

    /* Empty input and empty-input wrappers. */
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"", 0u, false, false,
                        ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 0, "empty encode rc=%d len=%d", rc,
          out_len);
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"", 0u, true, false,
                        ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 1 && ids[0] == 257,
          "empty+bos encode rc=%d len=%d", rc, out_len);
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"", 0u, false, true,
                        ids, 128, &out_len, work, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 1 && ids[0] == 258,
          "empty+eos encode rc=%d len=%d", rc, out_len);
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"", 0u, false, false,
                        NULL, 0, &out_len, NULL, 0);
    CHECK(rc == SLM_BPE_OK && out_len == 0,
          "empty encode with zero-capacity buffers rc=%d len=%d", rc, out_len);

    /* Byte tokenizer buffer overflow. */
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)hello, hello_len, false,
                        false, ids, 4, &out_len, work, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "byte max_ids overflow rc=%d", rc);
    CHECK(out_len == 0, "byte overflow left out_len=%d", out_len);
    rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"ab", 2u, true, true,
                        ids, 3, &out_len, work, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "byte eos overflow rc=%d", rc);

    /* Byte tokenizer invalid arguments. */
    CHECK(slm_bpe_encode(NULL, (const uint8_t *)"a", 1u, false, false, ids, 128,
                         &out_len, work, 128) == SLM_BPE_ERR_ARG,
          "NULL tbl encode accepted");
    CHECK(slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"a", 1u, false, false,
                         ids, 128, NULL, work, 128) == SLM_BPE_ERR_ARG,
          "NULL out_len encode accepted");
    CHECK(slm_bpe_encode(&byte_fx.tbl, NULL, 1u, false, false, ids, 128,
                         &out_len, work, 128) == SLM_BPE_ERR_ARG,
          "NULL utf8 with len>0 accepted");
    CHECK(slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"a", 1u, false, false,
                         NULL, 1, &out_len, work, 128) == SLM_BPE_ERR_ARG,
          "NULL out_ids with max_ids>0 accepted");
    CHECK(slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"a", 1u, false, false,
                         ids, -1, &out_len, work, 128) == SLM_BPE_ERR_ARG,
          "negative max_ids accepted");
    CHECK(slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)"a", 1u, false, false,
                         ids, 128, &out_len, work, -1) == SLM_BPE_ERR_ARG,
          "negative chunk_work_cap accepted");

    /* BPE merge order: single and multi-step chains. */
    const int32_t e_abcde[1] = {262};
    const int32_t e_abcde2[2] = {262, 262};
    const int32_t e_ababcde[2] = {259, 262};
    const int32_t e_spaces[5] = {262, 32, 259, 32, 259};
    const int32_t e_de_ab[3] = {261, 32, 259};
    const int32_t e_wrapped[3] = {257, 262, 258};
    const int32_t e_xyz[3] = {120, 121, 122};
    const int32_t e_de[1] = {261};
    const int32_t e_ab[1] = {259};
    check_encode(&bpe.tbl, "abcde", false, false, e_abcde, 1, "abcde");
    check_encode(&bpe.tbl, "abcdeabcde", false, false, e_abcde2, 2,
                 "abcdeabcde");
    check_encode(&bpe.tbl, "ababcde", false, false, e_ababcde, 2, "ababcde");
    check_encode(&bpe.tbl, "abcde ab ab", false, false, e_spaces, 5,
                 "abcde ab ab");
    check_encode(&bpe.tbl, "de ab", false, false, e_de_ab, 3, "de ab");
    check_encode(&bpe.tbl, "abcde", true, true, e_wrapped, 3, "abcde bos/eos");
    check_encode(&bpe.tbl, "xyz", false, false, e_xyz, 3, "xyz");
    check_encode(&bpe.tbl, "de", false, false, e_de, 1, "de");
    check_encode(&bpe.tbl, "ab", false, false, e_ab, 1, "ab");

    /* Exact-capacity success and overflow failures. */
    rc = slm_bpe_encode(&bpe.tbl, (const uint8_t *)"abcde", 5u, false, false,
                        ids, 1, &out_len, work, 5);
    CHECK(rc == SLM_BPE_OK && out_len == 1 && ids[0] == 262,
          "BPE exact-capacity encode rc=%d len=%d", rc, out_len);
    rc = slm_bpe_encode(&bpe.tbl, (const uint8_t *)"abcde", 5u, false, false,
                        ids, 128, &out_len, work, 3);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "small chunk_work_cap rc=%d", rc);
    CHECK(out_len == 0, "small chunk_work_cap left out_len=%d", out_len);
    rc = slm_bpe_encode(&bpe.tbl, (const uint8_t *)"abcde", 5u, false, false,
                        ids, 0, &out_len, work, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "BPE max_ids=0 overflow rc=%d", rc);
    rc = slm_bpe_encode(&bpe.tbl, (const uint8_t *)"abcde", 5u, true, false,
                        ids, 1, &out_len, work, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "BPE bos+chunk max_ids=1 rc=%d", rc);
    CHECK(out_len == 0, "BPE bos overflow left out_len=%d", out_len);
    rc = slm_bpe_encode(&bpe.tbl, (const uint8_t *)"abcde", 5u, false, true,
                        ids, 1, &out_len, work, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "BPE eos overflow rc=%d", rc);
    rc = slm_bpe_encode(&bpe.tbl, (const uint8_t *)"abcde", 5u, false, false,
                        ids, 128, &out_len, NULL, 16);
    CHECK(rc == SLM_BPE_ERR_ARG, "BPE NULL chunk_work rc=%d", rc);

    /* Encode/decode round-trips. */
    check_roundtrip(&byte_fx.tbl, "", false, false, "byte empty");
    check_roundtrip(&byte_fx.tbl, hello, false, false, "byte hello");
    check_roundtrip(&byte_fx.tbl, hello, true, true, "byte hello bos/eos");
    check_roundtrip(&bpe.tbl, "abcde", false, false, "bpe abcde");
    check_roundtrip(&bpe.tbl, "abcdeabcde", false, false, "bpe abcdeabcde");
    check_roundtrip(&bpe.tbl, "abcde ab ab", false, false, "bpe spaces");
    check_roundtrip(&bpe.tbl, "de ab abcde", true, true, "bpe mixed bos/eos");
    check_roundtrip(&bpe.tbl, "xyz 123", false, false, "bpe unmatched");

    free(bpe_blob);
    free(byte_blob);
}

/* Reviewer Finding 7: the zero-merge byte tokenizer needs no chunk_work
 * buffer; NULL / 0 must still encode non-empty text to exact raw byte IDs. */
static void test_bpe_zero_merge_null_chunk_work(void) {
    size_t byte_bytes = 0;
    uint8_t *byte_blob = build_slmt_blob(NULL, 0, &byte_bytes);
    CHECK(byte_blob != NULL, "failed to allocate byte SLMT blob");
    if (byte_blob == NULL) {
        return;
    }

    BpeFixture byte_fx;
    int rc = bpe_init_fixture(&byte_fx, byte_blob, byte_bytes, 16);
    CHECK(rc == SLM_BPE_OK, "byte tokenizer init rc=%d", rc);
    if (rc == SLM_BPE_OK) {
        const char *text = "hello 123";
        size_t text_len = strlen(text);
        int32_t ids[16];
        int out_len = -1;

        rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)text, text_len,
                            false, false, ids, 16, &out_len, NULL, 0);
        CHECK(rc == SLM_BPE_OK,
              "zero-merge NULL chunk_work encode rc=%d", rc);
        CHECK(out_len == (int)text_len,
              "zero-merge NULL chunk_work len=%d expect %zu", out_len, text_len);
        if (rc == SLM_BPE_OK && out_len == (int)text_len) {
            for (size_t i = 0; i < text_len; ++i) {
                CHECK(ids[i] == (int32_t)(uint8_t)text[i],
                      "zero-merge NULL chunk_work ids[%zu]=%d expect %d", i,
                      (int)ids[i], (int)(uint8_t)text[i]);
            }
        }

        /* BOS/EOS wrappers work without chunk_work as well. */
        out_len = -1;
        rc = slm_bpe_encode(&byte_fx.tbl, (const uint8_t *)text, text_len,
                            true, true, ids, 16, &out_len, NULL, 0);
        CHECK(rc == SLM_BPE_OK,
              "zero-merge NULL chunk_work bos/eos rc=%d", rc);
        CHECK(out_len == (int)text_len + 2,
              "zero-merge NULL chunk_work bos/eos len=%d expect %zu", out_len,
              text_len + 2u);
        if (rc == SLM_BPE_OK && out_len == (int)text_len + 2) {
            CHECK(ids[0] == 257 && ids[out_len - 1] == 258,
                  "zero-merge NULL chunk_work wrappers wrong: %d .. %d",
                  (int)ids[0], (int)ids[out_len - 1]);
            for (size_t i = 0; i < text_len; ++i) {
                CHECK(ids[i + 1u] == (int32_t)(uint8_t)text[i],
                      "zero-merge bos/eos ids[%zu]=%d expect %d", i + 1u,
                      (int)ids[i + 1u], (int)(uint8_t)text[i]);
            }
        }
    }

    free(byte_blob);
}

static void test_bpe_decode(void) {
    size_t bpe_bytes = 0;
    size_t byte_bytes = 0;
    uint8_t *bpe_blob = build_slmt_blob(k_bpe_merges, 4, &bpe_bytes);
    uint8_t *byte_blob = build_slmt_blob(NULL, 0, &byte_bytes);
    CHECK(bpe_blob != NULL && byte_blob != NULL, "failed to allocate SLMT blobs");
    if (bpe_blob == NULL || byte_blob == NULL) {
        free(bpe_blob);
        free(byte_blob);
        return;
    }
    BpeFixture bpe;
    BpeFixture byte_fx;
    CHECK(bpe_init_fixture(&bpe, bpe_blob, bpe_bytes, 16) == SLM_BPE_OK,
          "bpe init failed");
    CHECK(bpe_init_fixture(&byte_fx, byte_blob, byte_bytes, 16) == SLM_BPE_OK,
          "byte init failed");

    uint8_t out[128];
    int32_t stack[128];
    size_t out_len = 0;
    int rc;

    /* Expansion of a multi-step merge token. */
    const int32_t tok262[1] = {262};
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_OK, "decode 262 rc=%d", rc);
    CHECK(out_len == 5 && memcmp(out, "abcde", 5) == 0,
          "decode 262 len=%zu text=%.*s", out_len, (int)out_len, (char *)out);

    /* Concatenation of two tokens. */
    const int32_t tok_pair[2] = {259, 260};
    rc = slm_bpe_decode(&bpe.tbl, tok_pair, 2, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_OK, "decode 259,260 rc=%d", rc);
    CHECK(out_len == 5 && memcmp(out, "ababc", 5) == 0,
          "decode 259,260 len=%zu", out_len);

    /* Special tokens skipped vs rejected. */
    const int32_t tok_special_wrap[3] = {257, 262, 258};
    rc = slm_bpe_decode(&bpe.tbl, tok_special_wrap, 3, true, out, sizeof(out),
                        &out_len, stack, 128);
    CHECK(rc == SLM_BPE_OK, "decode specials skip=true rc=%d", rc);
    CHECK(out_len == 5 && memcmp(out, "abcde", 5) == 0,
          "decode specials skip=true len=%zu", out_len);
    out_len = 123;
    rc = slm_bpe_decode(&bpe.tbl, tok_special_wrap, 3, false, out, sizeof(out),
                        &out_len, stack, 128);
    CHECK(rc == SLM_BPE_ERR_FORMAT, "decode specials skip=false rc=%d", rc);

    const int32_t tok_specials_only[3] = {256, 257, 258};
    rc = slm_bpe_decode(&bpe.tbl, tok_specials_only, 3, true, out, sizeof(out),
                        &out_len, stack, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 0,
          "decode specials-only skip=true rc=%d len=%zu", rc, out_len);

    /* Byte tokenizer special handling. */
    const int32_t byte_hi[3] = {72, 256, 105};
    rc = slm_bpe_decode(&byte_fx.tbl, byte_hi, 3, true, out, sizeof(out),
                        &out_len, stack, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 2 && memcmp(out, "Hi", 2) == 0,
          "byte decode skip=true rc=%d len=%zu", rc, out_len);
    rc = slm_bpe_decode(&byte_fx.tbl, byte_hi, 3, false, out, sizeof(out),
                        &out_len, stack, 128);
    CHECK(rc == SLM_BPE_ERR_FORMAT, "byte decode skip=false special rc=%d", rc);
    const int32_t byte_plain[2] = {72, 105};
    rc = slm_bpe_decode(&byte_fx.tbl, byte_plain, 2, false, out, sizeof(out),
                        &out_len, stack, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 2 && memcmp(out, "Hi", 2) == 0,
          "byte decode skip=false plain rc=%d len=%zu", rc, out_len);

    /* Output buffer overflow. */
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, 4u, &out_len, stack, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "small max_bytes rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, 5u, &out_len, stack, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 5,
          "exact max_bytes rc=%d len=%zu", rc, out_len);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, 0u, &out_len, stack, 128);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "max_bytes=0 rc=%d", rc);

    /* Explicit stack capacity: token 262 needs depth 4. */
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), &out_len,
                        stack, 3);
    CHECK(rc == SLM_BPE_ERR_NOSPACE, "stack_cap=3 rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), &out_len,
                        stack, 4);
    CHECK(rc == SLM_BPE_OK && out_len == 5 && memcmp(out, "abcde", 5) == 0,
          "stack_cap=4 rc=%d len=%zu", rc, out_len);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), &out_len,
                        NULL, 16);
    CHECK(rc == SLM_BPE_ERR_ARG, "NULL stack_work rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), &out_len,
                        stack, 0);
    CHECK(rc == SLM_BPE_ERR_ARG, "stack_cap=0 rc=%d", rc);

    /* Invalid token IDs. */
    const int32_t tok_oob[1] = {263};
    rc = slm_bpe_decode(&bpe.tbl, tok_oob, 1, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_ERR_FORMAT, "id == vocab_size rc=%d", rc);
    const int32_t tok_neg[1] = {-1};
    rc = slm_bpe_decode(&bpe.tbl, tok_neg, 1, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_ERR_FORMAT, "negative id rc=%d", rc);

    /* Argument validation. */
    rc = slm_bpe_decode(NULL, tok262, 1, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_ERR_ARG, "NULL tbl decode rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), NULL,
                        stack, 128);
    CHECK(rc == SLM_BPE_ERR_ARG, "NULL out_len decode rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, NULL, 1, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_ERR_ARG, "NULL ids with n_ids>0 rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, NULL, 0, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_OK && out_len == 0,
          "NULL ids with n_ids=0 rc=%d len=%zu", rc, out_len);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, NULL, 8u, &out_len, stack, 128);
    CHECK(rc == SLM_BPE_ERR_ARG, "NULL out_bytes with max_bytes>0 rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, tok262, 1, true, out, sizeof(out), &out_len,
                        stack, -1);
    CHECK(rc == SLM_BPE_ERR_ARG, "negative stack_cap rc=%d", rc);
    rc = slm_bpe_decode(&bpe.tbl, tok262, -1, true, out, sizeof(out), &out_len,
                        stack, 128);
    CHECK(rc == SLM_BPE_ERR_ARG, "negative n_ids rc=%d", rc);

    free(bpe_blob);
    free(byte_blob);
}

int main(void) {
    test_dense_parse_header();
    test_dense_unaligned_blob();
    test_dense_header_overflow();
    test_dense_forward_prefill();
    test_sample_next_token();
    test_dense_generate();
    test_dense_generate_nonfinite_temperature();
    test_bpe_init();
    test_bpe_encode();
    test_bpe_zero_merge_null_chunk_work();
    test_bpe_decode();

    if (g_failures > 0) {
        fprintf(stderr, "test_model: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_model: all checks passed\n");
    return 0;
}
