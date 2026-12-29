/* slm_model.c — freestanding C11 dense Transformer LM inference engine (plan §1.8).
 *
 * Differential parity target: PyTorch TransformerLM in src/slm/model.py as
 * exercised by tests/spec_native.py P6, P7, P9.  Freestanding: only <math.h>,
 * <stdint.h>, <stddef.h> in addition to the project headers are permitted.
 */
#include "slm_model.h"

#include "slm_kernels.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define SLM_DENSE_HEADER_BYTES ((size_t)64)

static int slm_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int slm_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static uint32_t slm_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t slm_read_i32_le(const uint8_t *p) {
    /* Standard C11 type-punning via union; UBSan-clean. */
    union {
        uint32_t u;
        int32_t i;
    } cv;
    cv.u = slm_read_u32_le(p);
    return cv.i;
}

static float slm_read_f32_le(const uint8_t *p) {
    union {
        uint32_t u;
        float f;
    } cv;
    cv.u = slm_read_u32_le(p);
    return cv.f;
}

static int slm_dense_config_valid(const SlmDenseConfig *cfg) {
    if (cfg == NULL) {
        return 0;
    }
    if (cfg->n_layers < 1 || cfg->d_model < 1 || cfg->n_heads < 1 ||
        cfg->head_dim < 1 || cfg->ffn_hidden < 1 || cfg->vocab_size < 1 ||
        cfg->context_length < 1) {
        return 0;
    }
    if ((int64_t)cfg->n_heads * (int64_t)cfg->head_dim != (int64_t)cfg->d_model) {
        return 0;
    }
    if (cfg->head_dim % 2 != 0) {
        return 0;
    }
    if (cfg->eos_id < 0 || cfg->eos_id >= cfg->vocab_size) {
        return 0;
    }
    if (!isfinite((double)cfg->rms_eps) || !(cfg->rms_eps > 0.0f)) {
        return 0;
    }
    if (!isfinite((double)cfg->rope_theta) || !(cfg->rope_theta > 0.0f)) {
        return 0;
    }
    return 1;
}

/* Total float32 payload count: tok_emb + per-layer weights + norm_f. */
static int slm_dense_expected_floats(const SlmDenseConfig *cfg, size_t *out_floats) {
    size_t d = (size_t)cfg->d_model;
    size_t ffn = (size_t)cfg->ffn_hidden;
    size_t vocab = (size_t)cfg->vocab_size;
    size_t layers = (size_t)cfg->n_layers;
    size_t d2;
    size_t df;
    size_t emb;
    size_t per_layer = 0;
    size_t all_layers;
    size_t total;

    if (!slm_mul_size(d, d, &d2) || !slm_mul_size(d, ffn, &df) ||
        !slm_mul_size(vocab, d, &emb)) {
        return 0;
    }
    /* norm1 (d) + norm2 (d) + wq/wk/wv/wo (4*d^2) + w_up/w_down (2*d*ffn) */
    for (int i = 0; i < 2; ++i) {
        if (!slm_add_size(per_layer, d, &per_layer)) {
            return 0;
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (!slm_add_size(per_layer, d2, &per_layer)) {
            return 0;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!slm_add_size(per_layer, df, &per_layer)) {
            return 0;
        }
    }
    if (!slm_mul_size(layers, per_layer, &all_layers)) {
        return 0;
    }
    if (!slm_add_size(emb, all_layers, &total)) {
        return 0;
    }
    if (!slm_add_size(total, d, &total)) {
        return 0;
    }
    *out_floats = total;
    return 1;
}

int slm_dense_parse_header(const uint8_t *blob, size_t blob_bytes,
                           SlmDenseConfig *out_cfg, size_t *out_data_offset) {
    SlmDenseConfig cfg;
    size_t n_floats;
    size_t expected_bytes;

    if (blob == NULL || out_cfg == NULL || out_data_offset == NULL) {
        return -1;
    }
    if (blob_bytes < SLM_DENSE_HEADER_BYTES) {
        return -1;
    }
    if (blob[0] != (uint8_t)'S' || blob[1] != (uint8_t)'L' ||
        blob[2] != (uint8_t)'M' || blob[3] != (uint8_t)'1') {
        return -1;
    }
    if (slm_read_u32_le(blob + 4) != 1u || slm_read_u32_le(blob + 8) != 0u) {
        return -1;
    }
    if (slm_read_u32_le(blob + 52) != 0u || slm_read_u32_le(blob + 56) != 0u ||
        slm_read_u32_le(blob + 60) != 0u) {
        return -1;
    }

    cfg.n_layers = slm_read_i32_le(blob + 12);
    cfg.d_model = slm_read_i32_le(blob + 16);
    cfg.n_heads = slm_read_i32_le(blob + 20);
    cfg.head_dim = slm_read_i32_le(blob + 24);
    cfg.ffn_hidden = slm_read_i32_le(blob + 28);
    cfg.vocab_size = slm_read_i32_le(blob + 32);
    cfg.context_length = slm_read_i32_le(blob + 36);
    cfg.eos_id = slm_read_i32_le(blob + 40);
    cfg.rms_eps = slm_read_f32_le(blob + 44);
    cfg.rope_theta = slm_read_f32_le(blob + 48);

    if (!slm_dense_config_valid(&cfg)) {
        return -1;
    }
    if (!slm_dense_expected_floats(&cfg, &n_floats)) {
        return -1;
    }
    {
        size_t kv_floats = slm_dense_kv_floats(&cfg);
        size_t scratch_floats = slm_dense_scratch_floats(&cfg);
        if (kv_floats == 0 || scratch_floats == 0) {
            return -1;
        }
        /* K+V buffers together: kv_floats * 2 * sizeof(float) bytes. */
        if (kv_floats > SIZE_MAX / (2u * sizeof(float))) {
            return -1;
        }
    }
    if (n_floats > (SIZE_MAX - SLM_DENSE_HEADER_BYTES) / (size_t)4) {
        return -1;
    }
    expected_bytes = SLM_DENSE_HEADER_BYTES + n_floats * (size_t)4;
    if (blob_bytes != expected_bytes) {
        return -1;
    }

    *out_cfg = cfg;
    *out_data_offset = SLM_DENSE_HEADER_BYTES;
    return 0;
}

size_t slm_dense_kv_floats(const SlmDenseConfig *cfg) {
    size_t tmp;
    size_t total;

    if (cfg == NULL || cfg->n_layers < 1 || cfg->n_heads < 1 ||
        cfg->head_dim < 1 || cfg->context_length < 1) {
        return 0;
    }
    if (!slm_mul_size((size_t)cfg->n_layers, (size_t)cfg->n_heads, &total)) {
        return 0;
    }
    if (!slm_mul_size(total, (size_t)cfg->context_length, &tmp)) {
        return 0;
    }
    if (!slm_mul_size(tmp, (size_t)cfg->head_dim, &total)) {
        return 0;
    }
    return total;
}

size_t slm_dense_scratch_floats(const SlmDenseConfig *cfg) {
    size_t total = 0;

    if (cfg == NULL || cfg->d_model < 1 || cfg->context_length < 1 ||
        cfg->ffn_hidden < 1) {
        return 0;
    }
    for (int i = 0; i < 5; ++i) {
        if (!slm_add_size(total, (size_t)cfg->d_model, &total)) {
            return 0;
        }
    }
    if (!slm_add_size(total, (size_t)cfg->context_length, &total)) {
        return 0;
    }
    if (!slm_add_size(total, (size_t)cfg->ffn_hidden, &total)) {
        return 0;
    }
    return total;
}

int slm_dense_forward_token_f32(const uint8_t *blob, size_t blob_bytes,
                                int32_t token_id, int pos,
                                float *kv_k, float *kv_v,
                                float *scratch, float *out_logits) {
    SlmDenseConfig cfg;
    size_t data_offset = 0;
    const float *payload;
    const float *tok_emb;
    const float *w;
    float *x_inout;
    float *layer_scratch;
    const float *emb_row;
    size_t d;
    size_t d2;
    size_t ffn;
    size_t df;
    size_t kv_layer_stride;
    int rc;

    rc = slm_dense_parse_header(blob, blob_bytes, &cfg, &data_offset);
    if (rc != 0) {
        return rc;
    }
    if (kv_k == NULL || kv_v == NULL || scratch == NULL || out_logits == NULL) {
        return -1;
    }
    if (token_id < 0 || token_id >= cfg.vocab_size) {
        return -1;
    }
    if (pos < 0 || pos >= cfg.context_length) {
        return -1;
    }
    if (data_offset > blob_bytes) {
        return -1;
    }
    if (slm_dense_kv_floats(&cfg) == 0 || slm_dense_scratch_floats(&cfg) == 0) {
        return -1;
    }
    /* Payload is read as float32 in place; reject buffers whose payload start is
     * not 4-byte aligned instead of triggering misaligned access UB. */
    if (((uintptr_t)(blob + data_offset) & (uintptr_t)3u) != 0) {
        return -2;
    }

    d = (size_t)cfg.d_model;
    d2 = d * d; /* Safe: parse_header verified expected_floats fits size_t. */
    ffn = (size_t)cfg.ffn_hidden;
    df = d * ffn;

    payload = (const float *)(const void *)(blob + data_offset);
    tok_emb = payload;

    x_inout = scratch;
    layer_scratch = scratch + d;

    emb_row = tok_emb + (size_t)token_id * d;
    for (size_t i = 0; i < d; ++i) {
        x_inout[i] = emb_row[i];
    }

    w = tok_emb + (size_t)cfg.vocab_size * d;
    kv_layer_stride = (size_t)cfg.n_heads * (size_t)cfg.context_length *
                      (size_t)cfg.head_dim;
    for (int layer = 0; layer < (int)cfg.n_layers; ++layer) {
        const float *norm1 = w;
        const float *wq;
        const float *wk;
        const float *wv;
        const float *wo;
        const float *norm2;
        const float *w_up;
        const float *w_down;
        size_t kv_off = (size_t)layer * kv_layer_stride;

        w += d;
        wq = w;
        w += d2;
        wk = w;
        w += d2;
        wv = w;
        w += d2;
        wo = w;
        w += d2;
        norm2 = w;
        w += d;
        w_up = w;
        w += df;
        w_down = w;
        w += df;

        slm_decode_step_dense_f32(
            x_inout, kv_k + kv_off, kv_v + kv_off, norm1, wq, wk, wv, wo,
            norm2, w_up, w_down, layer_scratch, (int)cfg.d_model,
            (int)cfg.n_heads, (int)cfg.head_dim, (int)cfg.ffn_hidden,
            (int)cfg.context_length, pos, cfg.rms_eps, cfg.rope_theta);
    }

    {
        const float *norm_f = w;
        slm_rms_norm_f32(layer_scratch, x_inout, norm_f, (int)cfg.d_model,
                         cfg.rms_eps);
        slm_matvec_f32(out_logits, tok_emb, layer_scratch, (int)cfg.vocab_size,
                       (int)cfg.d_model);
    }
    return 0;
}

int slm_dense_prefill_f32(const uint8_t *blob, size_t blob_bytes,
                          const int32_t *prompt_ids, int prompt_len,
                          float *kv_k, float *kv_v,
                          float *scratch, float *out_last_logits) {
    SlmDenseConfig cfg;
    size_t data_offset = 0;
    int rc;

    rc = slm_dense_parse_header(blob, blob_bytes, &cfg, &data_offset);
    if (rc != 0) {
        return rc;
    }
    (void)data_offset;
    if (prompt_ids == NULL || kv_k == NULL || kv_v == NULL ||
        scratch == NULL || out_last_logits == NULL) {
        return -1;
    }
    if (prompt_len < 1 || prompt_len > (int)cfg.context_length) {
        return -1;
    }
    for (int pos = 0; pos < prompt_len; ++pos) {
        rc = slm_dense_forward_token_f32(blob, blob_bytes, prompt_ids[pos], pos,
                                         kv_k, kv_v, scratch, out_last_logits);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

int32_t slm_sample_next_token(const float *logits, int vocab_size,
                              float temperature, uint64_t *rng_state,
                              double *work_probs) {
    int32_t best_idx;
    float best_val;
    double max_logit;
    double inv_temp;
    double sum;
    double inv_sum;
    double cdf;
    double u;
    uint64_t state;
    uint64_t r;

    if (logits == NULL || vocab_size <= 0) {
        return -1;
    }
    if (!isfinite((double)temperature)) {
        return -1;
    }

    if (temperature <= 0.0f) {
        best_idx = 0;
        best_val = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }
        return best_idx;
    }

    if (rng_state == NULL || work_probs == NULL) {
        return -1;
    }

    /* Scan for finite maximum while detecting NaN, +inf, and -inf logits. */
    {
        int have_finite = 0;
        int have_nan = 0;
        int have_pos_inf = 0;
        int32_t pos_inf_idx = 0;
        int32_t finite_best_idx = 0;

        max_logit = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            float v = logits[i];
            if (isnan(v)) {
                have_nan = 1;
            } else if (isinf(v)) {
                if (v > 0.0f && !have_pos_inf) {
                    have_pos_inf = 1;
                    pos_inf_idx = i;
                }
            } else if (!have_finite || (double)v > max_logit) {
                have_finite = 1;
                max_logit = (double)v;
                finite_best_idx = i;
            }
        }

        if (!have_finite || have_nan || have_pos_inf) {
            /* Non-finite logits: deterministic valid fallback with clean probs. */
            int32_t chosen = have_pos_inf
                                 ? pos_inf_idx
                                 : (have_finite ? finite_best_idx : 0);
            for (int i = 0; i < vocab_size; ++i) {
                work_probs[i] = 0.0;
            }
            work_probs[chosen] = 1.0;
        } else {
            inv_temp = 1.0 / (double)temperature;
            sum = 0.0;
            for (int i = 0; i < vocab_size; ++i) {
                double p = exp(((double)logits[i] - max_logit) * inv_temp);
                work_probs[i] = p;
                sum += p;
            }
            if (!(sum > 0.0) || !isfinite(sum)) {
                for (int i = 0; i < vocab_size; ++i) {
                    work_probs[i] = 0.0;
                }
                work_probs[finite_best_idx] = 1.0;
            } else {
                inv_sum = 1.0 / sum;
                for (int i = 0; i < vocab_size; ++i) {
                    work_probs[i] *= inv_sum;
                }
            }
        }
    }

    /* xorshift64* with zero-state guard; u in [0, 1) with 53-bit resolution. */
    state = *rng_state;
    if (state == 0) {
        state = 1ULL;
    }
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    *rng_state = state;
    r = state * 0x2545F4914F6CDD1DULL;
    u = (double)(r >> 11) * (1.0 / 9007199254740992.0);

    cdf = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        cdf += work_probs[i];
        if (u < cdf) {
            return i;
        }
    }
    return vocab_size - 1;
}

int slm_dense_generate_f32(const uint8_t *blob, size_t blob_bytes,
                           const int32_t *prompt_ids, int prompt_len,
                           int max_new_tokens, float temperature,
                           int32_t eos_id, uint64_t *rng_state,
                           float *kv_k, float *kv_v, float *scratch,
                           float *logits_buf, double *work_probs,
                           int32_t *out_tokens, int *out_len) {
    SlmDenseConfig cfg;
    size_t data_offset = 0;
    int rc;

    if (out_len == NULL) {
        return -1;
    }
    *out_len = 0;

    if (!isfinite((double)temperature)) {
        return -1;
    }

    rc = slm_dense_parse_header(blob, blob_bytes, &cfg, &data_offset);
    if (rc != 0) {
        return rc;
    }
    (void)data_offset;
    if (prompt_ids == NULL || kv_k == NULL || kv_v == NULL ||
        scratch == NULL || logits_buf == NULL || out_tokens == NULL) {
        return -1;
    }
    if (prompt_len < 1 || prompt_len > (int)cfg.context_length) {
        return -1;
    }
    if (max_new_tokens < 0) {
        return -1;
    }
    if (max_new_tokens > (int)cfg.context_length - prompt_len) {
        return -1;
    }
    if (temperature > 0.0f && (rng_state == NULL || work_probs == NULL)) {
        return -1;
    }

    for (int i = 0; i < prompt_len; ++i) {
        out_tokens[i] = prompt_ids[i];
    }

    rc = slm_dense_prefill_f32(blob, blob_bytes, prompt_ids, prompt_len, kv_k,
                               kv_v, scratch, logits_buf);
    if (rc != 0) {
        return rc;
    }
    if (max_new_tokens == 0) {
        *out_len = prompt_len;
        return 0;
    }

    for (int step = 0; step < max_new_tokens; ++step) {
        int32_t next = slm_sample_next_token(logits_buf, (int)cfg.vocab_size,
                                             temperature, rng_state, work_probs);
        if (next < 0) {
            return -1;
        }
        out_tokens[prompt_len + step] = next;
        *out_len = prompt_len + step + 1;
        if (eos_id >= 0 && next == eos_id) {
            break;
        }
        if (step + 1 < max_new_tokens) {
            rc = slm_dense_forward_token_f32(blob, blob_bytes, next,
                                             prompt_len + step, kv_k, kv_v,
                                             scratch, logits_buf);
            if (rc != 0) {
                return rc;
            }
        }
    }
    return 0;
}
