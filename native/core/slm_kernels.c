/* slm_kernels.c — freestanding C11 inference microkernels (plan §1.8).
 *
 * Differential parity target: PyTorch reference in src/slm/{model,routing,quant}.py
 * as exercised by tests/spec_native.py.  No OS dependencies: only <math.h> in
 * addition to the types from slm_kernels.h.
 */
#include "slm_kernels.h"

#include <math.h>

static float slm_gelu_f32(float v) {
    /* Exact GELU, matching torch.nn.GELU(approximate="none"). */
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

void slm_rms_norm_f32(float *out, const float *x, const float *weight, int dim, float eps) {
    if (dim <= 0) {
        return;
    }
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double xi = (double)x[i];
        ss += xi * xi;
    }
    float mean = (float)(ss / (double)dim);
    float inv = 1.0f / sqrtf(mean + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = (x[i] * inv) * weight[i];
    }
}

void slm_rope_apply_f32(float *vec, int n_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    if (half <= 0) {
        return;
    }
    for (int h = 0; h < n_heads; ++h) {
        float *v = vec + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; ++i) {
            float inv_freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
            float angle = (float)pos * inv_freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float x1 = v[i];
            float x2 = v[i + half];
            v[i] = x1 * c - x2 * s;
            v[i + half] = x1 * s + x2 * c;
        }
    }
}

void slm_quantize_row_i8(int8_t *x_q, float *x_scale, const float *x, int dim) {
    float amax = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float a = fabsf(x[i]);
        if (isfinite(a) && a > amax) {
            amax = a;
        }
    }
    float scale = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
    *x_scale = scale;
    for (int i = 0; i < dim; ++i) {
        /* Guard NaN before casting; round half to even (IEEE 754 default),
         * matching torch.round.  Infinities clamp to the finite range. */
        float scaled = x[i] / scale;
        float rounded = isnan(scaled) ? 0.0f : nearbyintf(scaled);
        if (rounded < -127.0f) {
            rounded = -127.0f;
        }
        if (rounded > 127.0f) {
            rounded = 127.0f;
        }
        x_q[i] = (int8_t)rounded;
    }
}

void slm_matvec_f32(float *out, const float *W, const float *x, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        const float *row = W + (size_t)r * (size_t)in_dim;
        float acc = 0.0f;
        for (int c = 0; c < in_dim; ++c) {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

void slm_matvec_i8(float *out, const int8_t *W_q, const float *w_scale,
                   const int8_t *x_q, float x_scale, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        const int8_t *row = W_q + (size_t)r * (size_t)in_dim;
        int32_t acc = 0;
        for (int c = 0; c < in_dim; ++c) {
            acc += (int32_t)row[c] * (int32_t)x_q[c];
        }
        out[r] = (float)acc * (x_scale * w_scale[r]);
    }
}

void slm_dense_ffn_f32(float *out, const float *x, const float *w_up,
                       const float *w_down, float *scratch,
                       int d_model, int ffn_hidden) {
    slm_matvec_f32(scratch, w_up, x, ffn_hidden, d_model);
    for (int i = 0; i < ffn_hidden; ++i) {
        scratch[i] = slm_gelu_f32(scratch[i]);
    }
    slm_matvec_f32(out, w_down, scratch, d_model, ffn_hidden);
}

void slm_dense_ffn_i8(float *out, const float *x,
                      const int8_t *w_up_q, const float *w_up_scale,
                      const int8_t *w_down_q, const float *w_down_scale,
                      float *scratch_f32, int8_t *scratch_i8,
                      int d_model, int ffn_hidden) {
    float x_scale = 1.0f;
    slm_quantize_row_i8(scratch_i8, &x_scale, x, d_model);
    slm_matvec_i8(scratch_f32, w_up_q, w_up_scale, scratch_i8, x_scale,
                  ffn_hidden, d_model);
    for (int i = 0; i < ffn_hidden; ++i) {
        scratch_f32[i] = slm_gelu_f32(scratch_f32[i]);
    }
    float h_scale = 1.0f;
    slm_quantize_row_i8(scratch_i8, &h_scale, scratch_f32, ffn_hidden);
    slm_matvec_i8(out, w_down_q, w_down_scale, scratch_i8, h_scale,
                  d_model, ffn_hidden);
}

/* Router: raw logits -> greedy top_k directly on logits (descending, ties
 * broken toward the earlier expert index) -> max-shifted softmax of the
 * selected logits in float64 -> clamp gates to >= 1e-30 -> renormalize to
 * sum to 1.  Selecting before softmax preserves exact ordering for extreme
 * logits where full-softmax float32 probabilities would underflow to 0.
 * `probs` must hold n_experts floats (used as the logit scratch buffer). */
static void slm_router_select(const float *x, const float *w_router,
                              int d_model, int n_experts, int top_k,
                              float *probs, int32_t *out_indices,
                              float *out_gates) {
    if (n_experts <= 0 || top_k <= 0) {
        return;
    }
    if (top_k > n_experts) {
        top_k = n_experts;
    }

    for (int e = 0; e < n_experts; ++e) {
        const float *row = w_router + (size_t)e * (size_t)d_model;
        double acc = 0.0;
        for (int c = 0; c < d_model; ++c) {
            acc += (double)row[c] * (double)x[c];
        }
        probs[e] = (float)acc;
    }

    for (int j = 0; j < top_k; ++j) {
        out_indices[j] = -1;
    }
    for (int j = 0; j < top_k; ++j) {
        int best = -1;
        float best_val = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            int taken = 0;
            for (int j2 = 0; j2 < j; ++j2) {
                if ((int)out_indices[j2] == e) {
                    taken = 1;
                    break;
                }
            }
            if (taken) {
                continue;
            }
            if (best < 0 || probs[e] > best_val) {
                best = e;
                best_val = probs[e];
            }
        }
        out_indices[j] = (int32_t)best;
    }

    float max_sel = -INFINITY;
    for (int j = 0; j < top_k; ++j) {
        int e = (int)out_indices[j];
        if (e >= 0 && probs[e] > max_sel) {
            max_sel = probs[e];
        }
    }

    float gsum = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        int e = (int)out_indices[j];
        float g = 0.0f;
        if (e >= 0) {
            double ex = exp((double)probs[e] - (double)max_sel);
            g = (float)ex;
            if (!(g >= 1e-30f)) {
                g = 1e-30f;
            }
        }
        out_gates[j] = g;
        gsum += g;
    }
    if (gsum > 0.0f) {
        for (int j = 0; j < top_k; ++j) {
            out_gates[j] /= gsum;
        }
    } else {
        for (int j = 0; j < top_k; ++j) {
            out_gates[j] = 1.0f / (float)top_k;
        }
    }
}

void slm_routed_ffn_f32(float *out, const float *x, const float *w_router,
                        const float *w_up, const float *w_down, float *scratch,
                        int d_model, int expert_hidden, int n_experts, int top_k,
                        int32_t *out_indices, float *out_gates) {
    if (top_k > n_experts) {
        top_k = n_experts;
    }
    float *probs = scratch;
    float *hidden = probs + n_experts;
    float *expert_out = hidden + expert_hidden;

    slm_router_select(x, w_router, d_model, n_experts, top_k, probs,
                      out_indices, out_gates);
    for (int i = 0; i < d_model; ++i) {
        out[i] = 0.0f;
    }
    for (int j = 0; j < top_k; ++j) {
        int e = (int)out_indices[j];
        const float *wup_e = w_up + (size_t)e * (size_t)expert_hidden * (size_t)d_model;
        const float *wdn_e = w_down + (size_t)e * (size_t)d_model * (size_t)expert_hidden;
        slm_matvec_f32(hidden, wup_e, x, expert_hidden, d_model);
        for (int i = 0; i < expert_hidden; ++i) {
            hidden[i] = slm_gelu_f32(hidden[i]);
        }
        slm_matvec_f32(expert_out, wdn_e, hidden, d_model, expert_hidden);
        float g = out_gates[j];
        for (int i = 0; i < d_model; ++i) {
            out[i] += g * expert_out[i];
        }
    }
}

void slm_routed_ffn_i8(float *out, const float *x, const float *w_router,
                       const int8_t *w_up_q, const float *w_up_scale,
                       const int8_t *w_down_q, const float *w_down_scale,
                       float *scratch_f32, int8_t *scratch_i8,
                       int d_model, int expert_hidden, int n_experts, int top_k,
                       int32_t *out_indices, float *out_gates) {
    if (top_k > n_experts) {
        top_k = n_experts;
    }
    float *probs = scratch_f32;
    float *hidden = probs + n_experts;
    float *expert_out = hidden + expert_hidden;

    slm_router_select(x, w_router, d_model, n_experts, top_k, probs,
                      out_indices, out_gates);
    for (int i = 0; i < d_model; ++i) {
        out[i] = 0.0f;
    }
    for (int j = 0; j < top_k; ++j) {
        int e = (int)out_indices[j];
        const int8_t *wup_e = w_up_q + (size_t)e * (size_t)expert_hidden * (size_t)d_model;
        const float *wup_s = w_up_scale + (size_t)e * (size_t)expert_hidden;
        const int8_t *wdn_e = w_down_q + (size_t)e * (size_t)d_model * (size_t)expert_hidden;
        const float *wdn_s = w_down_scale + (size_t)e * (size_t)d_model;

        /* Re-quantize x per slot because scratch_i8 is reused for h_q. */
        float x_scale = 1.0f;
        slm_quantize_row_i8(scratch_i8, &x_scale, x, d_model);
        slm_matvec_i8(hidden, wup_e, wup_s, scratch_i8, x_scale,
                      expert_hidden, d_model);
        for (int i = 0; i < expert_hidden; ++i) {
            hidden[i] = slm_gelu_f32(hidden[i]);
        }
        float h_scale = 1.0f;
        slm_quantize_row_i8(scratch_i8, &h_scale, hidden, expert_hidden);
        slm_matvec_i8(expert_out, wdn_e, wdn_s, scratch_i8, h_scale,
                      d_model, expert_hidden);
        float g = out_gates[j];
        for (int i = 0; i < d_model; ++i) {
            out[i] += g * expert_out[i];
        }
    }
}

void slm_decode_step_dense_f32(float *x_inout, float *kv_k, float *kv_v,
                               const float *norm1_w,
                               const float *wq, const float *wk, const float *wv,
                               const float *wo, const float *norm2_w,
                               const float *w_up, const float *w_down,
                               float *scratch,
                               int d_model, int n_heads, int head_dim,
                               int ffn_hidden, int max_seq_len, int pos,
                               float rms_eps, float rope_theta) {
    if (pos < 0 || pos >= max_seq_len) {
        return;
    }
    float *xn = scratch;
    float *q = xn + d_model;
    float *k = q + d_model;
    float *v = k + d_model;
    float *scores = v + d_model;          /* lengths 0..pos in [0, max_seq_len) */
    float *hidden = scores + max_seq_len;

    /* 1) pre-attention RMSNorm */
    slm_rms_norm_f32(xn, x_inout, norm1_w, d_model, rms_eps);

    /* 2) q, k, v projections */
    slm_matvec_f32(q, wq, xn, d_model, d_model);
    slm_matvec_f32(k, wk, xn, d_model, d_model);
    slm_matvec_f32(v, wv, xn, d_model, d_model);

    /* 3) RoPE on q, k at position pos */
    slm_rope_apply_f32(q, n_heads, head_dim, pos, rope_theta);
    slm_rope_apply_f32(k, n_heads, head_dim, pos, rope_theta);

    /* 4) append k, v into static KV cache */
    for (int h = 0; h < n_heads; ++h) {
        size_t base = ((size_t)h * (size_t)max_seq_len + (size_t)pos) * (size_t)head_dim;
        const float *k_h = k + (size_t)h * (size_t)head_dim;
        const float *v_h = v + (size_t)h * (size_t)head_dim;
        for (int d = 0; d < head_dim; ++d) {
            kv_k[base + (size_t)d] = k_h[d];
            kv_v[base + (size_t)d] = v_h[d];
        }
    }

    /* 5) causal attention over positions 0..pos; reuse xn as attn_out */
    float *attn_out = xn;
    for (int h = 0; h < n_heads; ++h) {
        const float *q_h = q + (size_t)h * (size_t)head_dim;
        float max_s = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
            const float *k_t = kv_k + ((size_t)h * (size_t)max_seq_len + (size_t)t) * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += q_h[d] * k_t[d];
            }
            float s = dot / sqrtf((float)head_dim);
            scores[t] = s;
            if (s > max_s) {
                max_s = s;
            }
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            float e = expf(scores[t] - max_s);
            scores[t] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        float *attn_h = attn_out + (size_t)h * (size_t)head_dim;
        for (int d = 0; d < head_dim; ++d) {
            attn_h[d] = 0.0f;
        }
        for (int t = 0; t <= pos; ++t) {
            float p = scores[t] * inv_sum;
            const float *v_t = kv_v + ((size_t)h * (size_t)max_seq_len + (size_t)t) * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) {
                attn_h[d] += p * v_t[d];
            }
        }
    }

    /* 6) attention output projection + residual; reuse q as proj buffer */
    slm_matvec_f32(q, wo, attn_out, d_model, d_model);
    for (int i = 0; i < d_model; ++i) {
        x_inout[i] += q[i];
    }

    /* 7) pre-FFN RMSNorm, dense FFN, residual */
    slm_rms_norm_f32(xn, x_inout, norm2_w, d_model, rms_eps);
    slm_matvec_f32(hidden, w_up, xn, ffn_hidden, d_model);
    for (int i = 0; i < ffn_hidden; ++i) {
        hidden[i] = slm_gelu_f32(hidden[i]);
    }
    slm_matvec_f32(q, w_down, hidden, d_model, ffn_hidden);
    for (int i = 0; i < d_model; ++i) {
        x_inout[i] += q[i];
    }
}
