/* test_kernels.c — C test suite for the freestanding inference microkernels.
 *
 * Built with -fsanitize=address,undefined -Wall -Wextra -Werror.
 * Assertions are explicit (not <assert.h>) so they remain active under any
 * optimization/NDEBUG setting.
 */
#include "slm_kernels.h"

#include <math.h>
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

#define CHECK_MSG(cond, msg) CHECK(cond, "%s", msg)

static uint32_t g_rng = 123456789u;

static void rng_reset(uint32_t seed) { g_rng = seed; }

static uint32_t rng_next(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float rng_float(float lo, float hi) {
    float u = (float)(rng_next() >> 8) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static void fill_rand(float *dst, int n, float lo, float hi) {
    for (int i = 0; i < n; ++i) {
        dst[i] = rng_float(lo, hi);
    }
}

static double max_abs_diff(const float *a, const float *b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

static double rel_err_norm(const float *a, const float *b, int n) {
    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den < 1e-12) {
        den = 1e-12;
    }
    return sqrt(num / den);
}

static float ref_gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

/* ------------------------------------------------------------------------- */
/* RMSNorm                                                                    */
/* ------------------------------------------------------------------------- */

static void ref_rms_norm_f32(float *out, const float *x, const float *w, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        ss += (double)x[i] * (double)x[i];
    }
    double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = (float)((double)x[i] * inv * (double)w[i]);
    }
}

static void test_rms_norm(void) {
    rng_reset(101u);
    int dims[4] = {1, 8, 32, 256};
    for (int k = 0; k < 4; ++k) {
        int dim = dims[k];
        float x[256], w[256], out[256], ref[256];
        fill_rand(x, dim, -3.0f, 3.0f);
        fill_rand(w, dim, -2.0f, 2.0f);
        memset(out, 0, sizeof(out));
        slm_rms_norm_f32(out, x, w, dim, 1e-6f);
        ref_rms_norm_f32(ref, x, w, dim, 1e-6f);
        double d = max_abs_diff(out, ref, dim);
        CHECK(d < 1e-5, "rms_norm dim=%d max abs diff=%g", dim, d);
    }

    /* Zero vector stays zero; weight scaling works. */
    float z[8] = {0};
    float w1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    float zo[8] = {0};
    slm_rms_norm_f32(zo, z, w1, 8, 1e-6f);
    for (int i = 0; i < 8; ++i) {
        CHECK(zo[i] == 0.0f, "rms_norm zero input out[%d]=%g", i, (double)zo[i]);
    }

    /* Constant input x=2, weight=3, eps=0 -> out = 2*3/2 = 3. */
    float c[4] = {2, 2, 2, 2};
    float w3[4] = {3, 3, 3, 3};
    float co[4];
    slm_rms_norm_f32(co, c, w3, 4, 0.0f);
    for (int i = 0; i < 4; ++i) {
        CHECK(fabsf(co[i] - 3.0f) < 1e-6f, "rms_norm constant out[%d]=%g", i, (double)co[i]);
    }
}

/* ------------------------------------------------------------------------- */
/* RoPE                                                                       */
/* ------------------------------------------------------------------------- */

static void ref_rope_f32(float *vec, int n_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *v = vec + h * head_dim;
        for (int i = 0; i < half; ++i) {
            double inv = 1.0 / pow((double)theta, (double)(2 * i) / (double)head_dim);
            double ang = (double)pos * inv;
            double c = cos(ang);
            double s = sin(ang);
            double x1 = (double)v[i];
            double x2 = (double)v[i + half];
            v[i] = (float)(x1 * c - x2 * s);
            v[i + half] = (float)(x1 * s + x2 * c);
        }
    }
}

static void test_rope(void) {
    rng_reset(202u);

    /* pos=0 is identity for all heads. */
    float id[3 * 4];
    fill_rand(id, 12, -2.0f, 2.0f);
    float before[12];
    memcpy(before, id, sizeof(id));
    slm_rope_apply_f32(id, 3, 4, 0, 10000.0f);
    CHECK(max_abs_diff(id, before, 12) < 1e-6, "rope pos=0 not identity");

    int head_dims[3] = {2, 4, 8};
    int head_counts[3] = {1, 3, 2};
    int positions[4] = {1, 3, 7, 31};
    for (int hd_i = 0; hd_i < 3; ++hd_i) {
        int head_dim = head_dims[hd_i];
        int n_heads = head_counts[hd_i];
        int total = n_heads * head_dim;
        for (int p_i = 0; p_i < 4; ++p_i) {
            int pos = positions[p_i];
            float vec[32], ref[32];
            fill_rand(vec, total, -2.0f, 2.0f);
            memcpy(ref, vec, (size_t)total * sizeof(float));
            slm_rope_apply_f32(vec, n_heads, head_dim, pos, 10000.0f);
            ref_rope_f32(ref, n_heads, head_dim, pos, 10000.0f);
            double d = max_abs_diff(vec, ref, total);
            CHECK(d < 1e-5, "rope h=%d hd=%d pos=%d diff=%g", n_heads, head_dim, pos, d);

            /* RoPE preserves the L2 norm of every head. */
            for (int h = 0; h < n_heads; ++h) {
                double n0 = 0.0, n1 = 0.0;
                for (int i = 0; i < head_dim; ++i) {
                    double orig = (double)ref[h * head_dim + i];
                    double rot = (double)vec[h * head_dim + i];
                    n0 += orig * orig;
                    n1 += rot * rot;
                }
                CHECK(fabs(n0 - n1) < 1e-5 * (n0 + 1.0), "rope norm drift head=%d", h);
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Quantize + matvec                                                          */
/* ------------------------------------------------------------------------- */

static void test_quantize_and_matvec(void) {
    /* Known quantization values. */
    float x[4] = {1.0f, 0.4f, -0.8f, -0.001f};
    int8_t q[4];
    float scale = 0.0f;
    slm_quantize_row_i8(q, &scale, x, 4);
    CHECK(fabsf(scale - 1.0f / 127.0f) < 1e-9f, "quantize scale=%g", (double)scale);
    CHECK(q[0] == 127, "quantize q[0]=%d", (int)q[0]);
    CHECK(q[1] == 51, "quantize q[1]=%d", (int)q[1]);
    CHECK(q[2] == -102, "quantize q[2]=%d", (int)q[2]);
    CHECK(q[3] == 0, "quantize q[3]=%d", (int)q[3]);

    /* Zero row uses eps floor and produces all zeros. */
    float z[4] = {0, 0, 0, 0};
    int8_t zq[4] = {9, 9, 9, 9};
    float zscale = 0.0f;
    slm_quantize_row_i8(zq, &zscale, z, 4);
    float expect_scale = 1e-8f / 127.0f;
    CHECK(fabsf(zscale - expect_scale) < 1e-15f, "quantize zero scale=%g", (double)zscale);
    for (int i = 0; i < 4; ++i) {
        CHECK(zq[i] == 0, "quantize zero q[%d]=%d", i, (int)zq[i]);
    }

    /* matvec_f32 vs double reference. */
    rng_reset(303u);
    int out_dim = 5;
    int in_dim = 7;
    float W[5 * 7], xv[7], out[5], ref[5];
    fill_rand(W, out_dim * in_dim, -1.0f, 1.0f);
    fill_rand(xv, in_dim, -1.0f, 1.0f);
    slm_matvec_f32(out, W, xv, out_dim, in_dim);
    for (int r = 0; r < out_dim; ++r) {
        double acc = 0.0;
        for (int c = 0; c < in_dim; ++c) {
            acc += (double)W[r * in_dim + c] * (double)xv[c];
        }
        ref[r] = (float)acc;
    }
    CHECK(max_abs_diff(out, ref, out_dim) < 1e-6, "matvec_f32 mismatch");

    /* matvec_i8 vs exact integer-dot reference. */
    int8_t Wq[5 * 7];
    float w_scale[5];
    int8_t xq[7];
    float x_scale = 0.0f;
    for (int r = 0; r < out_dim; ++r) {
        slm_quantize_row_i8(Wq + r * in_dim, &w_scale[r], W + r * in_dim, in_dim);
    }
    slm_quantize_row_i8(xq, &x_scale, xv, in_dim);
    slm_matvec_i8(out, Wq, w_scale, xq, x_scale, out_dim, in_dim);
    for (int r = 0; r < out_dim; ++r) {
        int64_t acc = 0;
        for (int c = 0; c < in_dim; ++c) {
            acc += (int64_t)Wq[r * in_dim + c] * (int64_t)xq[c];
            CHECK(Wq[r * in_dim + c] >= -127 && Wq[r * in_dim + c] <= 127,
                  "quantized weight out of range");
        }
        double expect = (double)acc * ((double)x_scale * (double)w_scale[r]);
        CHECK(fabs((double)out[r] - expect) <= 1e-5 * (fabs(expect) + 1.0),
              "matvec_i8 r=%d got %g expect %g", r, (double)out[r], expect);
    }

    /* Injected scaling: with q weights all 127, scale 1/127, x q all 1. */
    int8_t Wones[2 * 3] = {127, 127, 127, 127, 127, 127};
    float scales[2] = {1.0f / 127.0f, 2.0f / 127.0f};
    int8_t xones[3] = {1, 1, 1};
    float o2[2];
    slm_matvec_i8(o2, Wones, scales, xones, 1.0f, 2, 3);
    CHECK(fabsf(o2[0] - 3.0f) < 1e-5f, "matvec_i8 injected row0=%g", (double)o2[0]);
    CHECK(fabsf(o2[1] - 6.0f) < 1e-5f, "matvec_i8 injected row1=%g", (double)o2[1]);
}

/* ------------------------------------------------------------------------- */
/* Dense FFN                                                                  */
/* ------------------------------------------------------------------------- */

static void ref_dense_ffn_f32(float *out, const float *x, const float *w_up,
                              const float *w_down, int d_model, int ffn_hidden) {
    double *hidden = (double *)malloc((size_t)ffn_hidden * sizeof(double));
    if (hidden == NULL) {
        CHECK_MSG(0, "malloc failed in ref_dense_ffn_f32");
        return;
    }
    for (int r = 0; r < ffn_hidden; ++r) {
        double acc = 0.0;
        for (int c = 0; c < d_model; ++c) {
            acc += (double)w_up[r * d_model + c] * (double)x[c];
        }
        hidden[r] = 0.5 * acc * (1.0 + erf(acc * 0.7071067811865475));
    }
    for (int r = 0; r < d_model; ++r) {
        double acc = 0.0;
        for (int c = 0; c < ffn_hidden; ++c) {
            acc += (double)w_down[r * ffn_hidden + c] * hidden[c];
        }
        out[r] = (float)acc;
    }
    free(hidden);
}

static void test_dense_ffn(void) {
    rng_reset(404u);

    /* Exact GELU anchors via 1x1 FFN: gelu(1) and gelu(-1). */
    float one_out = 0.0f, one_scratch = 0.0f, w1 = 1.0f;
    float pos1 = 1.0f;
    slm_dense_ffn_f32(&one_out, &pos1, &w1, &w1, &one_scratch, 1, 1);
    CHECK(fabsf(one_out - 0.8413447460685429f) < 1e-6f,
          "gelu(1)=%g", (double)one_out);
    float neg1 = -1.0f;
    slm_dense_ffn_f32(&one_out, &neg1, &w1, &w1, &one_scratch, 1, 1);
    CHECK(fabsf(one_out - (-0.15865525393145707f)) < 1e-6f,
          "gelu(-1)=%g", (double)one_out);

    int d_model = 8;
    int ffn_hidden = 16;
    float x[8];
    float w_up[16 * 8];
    float w_down[8 * 16];
    fill_rand(x, d_model, -1.5f, 1.5f);
    fill_rand(w_up, ffn_hidden * d_model, -0.5f, 0.5f);
    fill_rand(w_down, d_model * ffn_hidden, -0.5f, 0.5f);

    float out[8], ref[8], scratch[16];
    slm_dense_ffn_f32(out, x, w_up, w_down, scratch, d_model, ffn_hidden);
    ref_dense_ffn_f32(ref, x, w_up, w_down, d_model, ffn_hidden);
    double d = max_abs_diff(out, ref, d_model);
    CHECK(d < 1e-4, "dense_ffn_f32 max abs diff=%g", d);

    /* int8 dense FFN: quantize weights per output row, check bounded error. */
    int8_t w_up_q[16 * 8];
    int8_t w_down_q[8 * 16];
    float w_up_scale[16];
    float w_down_scale[8];
    for (int r = 0; r < ffn_hidden; ++r) {
        slm_quantize_row_i8(w_up_q + r * d_model, &w_up_scale[r],
                            w_up + r * d_model, d_model);
    }
    for (int r = 0; r < d_model; ++r) {
        slm_quantize_row_i8(w_down_q + r * ffn_hidden, &w_down_scale[r],
                            w_down + r * ffn_hidden, ffn_hidden);
    }
    float out_i8[8], scratch_f32[16];
    int8_t scratch_i8[16];
    slm_dense_ffn_i8(out_i8, x, w_up_q, w_up_scale, w_down_q, w_down_scale,
                     scratch_f32, scratch_i8, d_model, ffn_hidden);
    double rel = rel_err_norm(out_i8, out, d_model);
    CHECK(rel < 0.10, "dense_ffn_i8 rel_err=%g", rel);
    for (int i = 0; i < d_model; ++i) {
        CHECK(isfinite(out_i8[i]), "dense_ffn_i8 non-finite out[%d]", i);
    }
}

/* ------------------------------------------------------------------------- */
/* Routed FFN                                                                 */
/* ------------------------------------------------------------------------- */

static void quantize_matrix_rows(const float *src, int rows, int cols,
                                 int8_t *dst_q, float *dst_scale) {
    for (int r = 0; r < rows; ++r) {
        slm_quantize_row_i8(dst_q + (size_t)r * (size_t)cols, &dst_scale[r],
                            src + (size_t)r * (size_t)cols, cols);
    }
}

static void test_routed_ffn(void) {
    rng_reset(505u);
    int d_model = 8;
    int expert_hidden = 8;
    int n_experts = 5;
    int top_k = 2;

    float x[8];
    float w_router[5 * 8];
    float w_up[5 * 8 * 8];
    float w_down[5 * 8 * 8];
    fill_rand(x, d_model, -1.0f, 1.0f);
    fill_rand(w_router, n_experts * d_model, -0.5f, 0.5f);
    fill_rand(w_up, n_experts * expert_hidden * d_model, -0.5f, 0.5f);
    fill_rand(w_down, n_experts * d_model * expert_hidden, -0.5f, 0.5f);

    float out[8];
    float scratch[5 + 8 + 8];
    int32_t idx[2];
    float gates[2];
    slm_routed_ffn_f32(out, x, w_router, w_up, w_down, scratch,
                       d_model, expert_hidden, n_experts, top_k, idx, gates);

    /* Independent router reference (double precision). */
    double logits[5];
    double maxz = -1e300;
    for (int e = 0; e < n_experts; ++e) {
        double acc = 0.0;
        for (int c = 0; c < d_model; ++c) {
            acc += (double)w_router[e * d_model + c] * (double)x[c];
        }
        logits[e] = acc;
        if (acc > maxz) {
            maxz = acc;
        }
    }
    double probs[5];
    double sum = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        probs[e] = exp(logits[e] - maxz);
        sum += probs[e];
    }
    for (int e = 0; e < n_experts; ++e) {
        probs[e] /= sum;
    }
    int exp_idx[2] = {-1, -1};
    for (int j = 0; j < top_k; ++j) {
        int best = -1;
        double best_val = 0.0;
        for (int e = 0; e < n_experts; ++e) {
            int taken = 0;
            for (int j2 = 0; j2 < j; ++j2) {
                if (exp_idx[j2] == e) {
                    taken = 1;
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
        exp_idx[j] = best;
    }
    double gsum = probs[exp_idx[0]] + probs[exp_idx[1]];
    for (int j = 0; j < top_k; ++j) {
        CHECK(idx[j] == exp_idx[j], "routed idx[%d]=%d expect %d",
              j, (int)idx[j], exp_idx[j]);
        CHECK(idx[j] >= 0 && idx[j] < n_experts, "routed idx out of range");
        double eg = probs[exp_idx[j]] / gsum;
        CHECK(fabs((double)gates[j] - eg) < 1e-5,
              "routed gate[%d]=%g expect %g", j, (double)gates[j], eg);
    }
    CHECK(idx[0] != idx[1], "routed indices not distinct");
    CHECK(fabsf(gates[0] + gates[1] - 1.0f) < 1e-5f,
          "routed gates sum=%g", (double)(gates[0] + gates[1]));
    CHECK(gates[0] > 0.0f && gates[1] > 0.0f, "routed gates not positive");

    /* Brute-force expert output reference using core primitives. */
    float ref_out[8] = {0};
    for (int j = 0; j < top_k; ++j) {
        int e = exp_idx[j];
        float hidden[8], eo[8];
        slm_matvec_f32(hidden, w_up + e * expert_hidden * d_model, x,
                       expert_hidden, d_model);
        for (int i = 0; i < expert_hidden; ++i) {
            hidden[i] = ref_gelu(hidden[i]);
        }
        slm_matvec_f32(eo, w_down + e * d_model * expert_hidden, hidden,
                       d_model, expert_hidden);
        for (int i = 0; i < d_model; ++i) {
            ref_out[i] += (float)(probs[e] / gsum) * eo[i];
        }
    }
    double d = max_abs_diff(out, ref_out, d_model);
    CHECK(d < 1e-4, "routed_ffn_f32 max abs diff=%g", d);

    /* Tie-breaking: equal logits pick earlier indices [0, 1], gates [0.5, 0.5]. */
    float zero_router[5 * 8] = {0};
    float out_tie[8];
    int32_t idx_tie[2];
    float gates_tie[2];
    slm_routed_ffn_f32(out_tie, x, zero_router, w_up, w_down, scratch,
                       d_model, expert_hidden, n_experts, top_k, idx_tie, gates_tie);
    CHECK(idx_tie[0] == 0 && idx_tie[1] == 1,
          "routed tie idx=[%d,%d] expect [0,1]", (int)idx_tie[0], (int)idx_tie[1]);
    CHECK(fabsf(gates_tie[0] - 0.5f) < 1e-6f && fabsf(gates_tie[1] - 0.5f) < 1e-6f,
          "routed tie gates=[%g,%g]", (double)gates_tie[0], (double)gates_tie[1]);

    /* Tie between experts 1 and 3 on the top logit picks [1, 3]. */
    float tie_x[8] = {1.0f, 0, 0, 0, 0, 0, 0, 0};
    float crafted[5 * 8] = {0};
    crafted[0 * 8 + 0] = 0.0f;
    crafted[1 * 8 + 0] = 2.0f;
    crafted[2 * 8 + 0] = 1.0f;
    crafted[3 * 8 + 0] = 2.0f;
    crafted[4 * 8 + 0] = -1.0f;
    int32_t idx_c[2];
    float gates_c[2];
    float out_c[8];
    slm_routed_ffn_f32(out_c, tie_x, crafted, w_up, w_down, scratch,
                       d_model, expert_hidden, n_experts, top_k, idx_c, gates_c);
    CHECK(idx_c[0] == 1 && idx_c[1] == 3,
          "routed crafted idx=[%d,%d] expect [1,3]", (int)idx_c[0], (int)idx_c[1]);

    /* int8 routed FFN: same indices, finite, bounded error. */
    int8_t *w_up_q = (int8_t *)malloc((size_t)n_experts * expert_hidden * d_model);
    int8_t *w_down_q = (int8_t *)malloc((size_t)n_experts * d_model * expert_hidden);
    float *w_up_s = (float *)malloc((size_t)n_experts * expert_hidden * sizeof(float));
    float *w_down_s = (float *)malloc((size_t)n_experts * d_model * sizeof(float));
    CHECK(w_up_q && w_down_q && w_up_s && w_down_s, "routed i8 alloc failed");
    if (w_up_q && w_down_q && w_up_s && w_down_s) {
        quantize_matrix_rows(w_up, n_experts * expert_hidden, d_model,
                             w_up_q, w_up_s);
        quantize_matrix_rows(w_down, n_experts * d_model, expert_hidden,
                             w_down_q, w_down_s);
        float out_i8[8];
        float scratch_f32[5 + 8 + 8];
        int8_t scratch_i8[8];
        int32_t idx_i8[2];
        float gates_i8[2];
        slm_routed_ffn_i8(out_i8, x, w_router,
                          w_up_q, w_up_s, w_down_q, w_down_s,
                          scratch_f32, scratch_i8,
                          d_model, expert_hidden, n_experts, top_k,
                          idx_i8, gates_i8);
        CHECK(idx_i8[0] == idx[0] && idx_i8[1] == idx[1],
              "routed i8 idx=[%d,%d] expect [%d,%d]",
              (int)idx_i8[0], (int)idx_i8[1], (int)idx[0], (int)idx[1]);
        CHECK(fabsf(gates_i8[0] + gates_i8[1] - 1.0f) < 1e-4f,
              "routed i8 gates sum=%g", (double)(gates_i8[0] + gates_i8[1]));
        double rel = rel_err_norm(out_i8, out, d_model);
        CHECK(rel < 0.15, "routed i8 rel_err=%g", rel);
        for (int i = 0; i < d_model; ++i) {
            CHECK(isfinite(out_i8[i]), "routed i8 non-finite out[%d]", i);
        }
    }
    free(w_up_q);
    free(w_down_q);
    free(w_up_s);
    free(w_down_s);
}

/* ------------------------------------------------------------------------- */
/* Multi-step KV-cache decode step                                            */
/* ------------------------------------------------------------------------- */

#define DEC_MAX 16

/* Test-local reference decode step composed from core primitives with
 * double-precision attention accumulation. */
static void ref_decode_step(float *x,
                            float *kv_k, float *kv_v,
                            const float *norm1_w,
                            const float *wq, const float *wk, const float *wv,
                            const float *wo, const float *norm2_w,
                            const float *w_up, const float *w_down,
                            int d_model, int n_heads, int head_dim,
                            int ffn_hidden, int max_seq_len, int pos,
                            float eps, float theta) {
    float xn[32], q[32], k[32], v[32], attn[32], proj[32], hidden[64];
    slm_rms_norm_f32(xn, x, norm1_w, d_model, eps);
    slm_matvec_f32(q, wq, xn, d_model, d_model);
    slm_matvec_f32(k, wk, xn, d_model, d_model);
    slm_matvec_f32(v, wv, xn, d_model, d_model);
    slm_rope_apply_f32(q, n_heads, head_dim, pos, theta);
    slm_rope_apply_f32(k, n_heads, head_dim, pos, theta);
    for (int h = 0; h < n_heads; ++h) {
        for (int dd = 0; dd < head_dim; ++dd) {
            kv_k[(h * max_seq_len + pos) * head_dim + dd] = k[h * head_dim + dd];
            kv_v[(h * max_seq_len + pos) * head_dim + dd] = v[h * head_dim + dd];
        }
    }
    for (int h = 0; h < n_heads; ++h) {
        double scores[DEC_MAX];
        double max_s = -1e300;
        for (int t = 0; t <= pos; ++t) {
            double dot = 0.0;
            for (int dd = 0; dd < head_dim; ++dd) {
                dot += (double)q[h * head_dim + dd] *
                       (double)kv_k[(h * max_seq_len + t) * head_dim + dd];
            }
            double s = dot / sqrt((double)head_dim);
            scores[t] = s;
            if (s > max_s) {
                max_s = s;
            }
        }
        double sum = 0.0;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = exp(scores[t] - max_s);
            sum += scores[t];
        }
        for (int dd = 0; dd < head_dim; ++dd) {
            double acc = 0.0;
            for (int t = 0; t <= pos; ++t) {
                acc += (scores[t] / sum) *
                       (double)kv_v[(h * max_seq_len + t) * head_dim + dd];
            }
            attn[h * head_dim + dd] = (float)acc;
        }
    }
    slm_matvec_f32(proj, wo, attn, d_model, d_model);
    for (int i = 0; i < d_model; ++i) {
        x[i] += proj[i];
    }
    slm_rms_norm_f32(xn, x, norm2_w, d_model, eps);
    slm_matvec_f32(hidden, w_up, xn, ffn_hidden, d_model);
    for (int i = 0; i < ffn_hidden; ++i) {
        hidden[i] = ref_gelu(hidden[i]);
    }
    slm_matvec_f32(proj, w_down, hidden, d_model, ffn_hidden);
    for (int i = 0; i < d_model; ++i) {
        x[i] += proj[i];
    }
}

static void test_decode_step(void) {
    rng_reset(606u);
    int d_model = 8;
    int n_heads = 2;
    int head_dim = 4;
    int ffn_hidden = 16;
    int max_seq_len = 8;
    int seq_len = 5;
    int kv_size = n_heads * max_seq_len * head_dim;

    float norm1_w[8], norm2_w[8];
    float wq[64], wk[64], wv[64], wo[64];
    float w_up[16 * 8], w_down[8 * 16];
    float x_tokens[5][8];
    fill_rand(norm1_w, d_model, 0.5f, 1.5f);
    fill_rand(norm2_w, d_model, 0.5f, 1.5f);
    fill_rand(wq, d_model * d_model, -0.5f, 0.5f);
    fill_rand(wk, d_model * d_model, -0.5f, 0.5f);
    fill_rand(wv, d_model * d_model, -0.5f, 0.5f);
    fill_rand(wo, d_model * d_model, -0.5f, 0.5f);
    fill_rand(w_up, ffn_hidden * d_model, -0.5f, 0.5f);
    fill_rand(w_down, d_model * ffn_hidden, -0.5f, 0.5f);
    for (int p = 0; p < seq_len; ++p) {
        fill_rand(x_tokens[p], d_model, -1.0f, 1.0f);
    }

    float kv_k[2 * 8 * 4];
    float kv_v[2 * 8 * 4];
    float ref_kv_k[2 * 8 * 4];
    float ref_kv_v[2 * 8 * 4];
    memset(kv_k, 0, sizeof(kv_k));
    memset(kv_v, 0, sizeof(kv_v));
    memset(ref_kv_k, 0, sizeof(ref_kv_k));
    memset(ref_kv_v, 0, sizeof(ref_kv_v));

    /* Sentinel in an untouched future slot must survive every decode step. */
    float sentinel = 123.5f;
    kv_k[kv_size - 1] = sentinel;
    kv_v[kv_size - 1] = sentinel;
    ref_kv_k[kv_size - 1] = sentinel;
    ref_kv_v[kv_size - 1] = sentinel;

    float scratch[4 * 8 + 8 + 16];
    float clean_out[5][8];

    for (int pos = 0; pos < seq_len; ++pos) {
        float x_inc[8], x_ref[8];
        memcpy(x_inc, x_tokens[pos], sizeof(x_inc));
        memcpy(x_ref, x_tokens[pos], sizeof(x_ref));

        slm_decode_step_dense_f32(x_inc, kv_k, kv_v,
                                  norm1_w, wq, wk, wv, wo, norm2_w,
                                  w_up, w_down, scratch,
                                  d_model, n_heads, head_dim, ffn_hidden,
                                  max_seq_len, pos, 1e-6f, 10000.0f);
        ref_decode_step(x_ref, ref_kv_k, ref_kv_v,
                        norm1_w, wq, wk, wv, wo, norm2_w,
                        w_up, w_down,
                        d_model, n_heads, head_dim, ffn_hidden,
                        max_seq_len, pos, 1e-6f, 10000.0f);

        double dx = max_abs_diff(x_inc, x_ref, d_model);
        CHECK(dx < 1e-4, "decode pos=%d output diff=%g", pos, dx);
        double dk = max_abs_diff(kv_k, ref_kv_k, kv_size);
        CHECK(dk < 1e-6, "decode pos=%d kv_k diff=%g", pos, dk);
        double dv = max_abs_diff(kv_v, ref_kv_v, kv_size);
        CHECK(dv < 1e-6, "decode pos=%d kv_v diff=%g", pos, dv);
        memcpy(clean_out[pos], x_inc, sizeof(x_inc));
    }

    CHECK(kv_k[kv_size - 1] == sentinel, "decode overwrote future kv_k slot");
    CHECK(kv_v[kv_size - 1] == sentinel, "decode overwrote future kv_v slot");

    /* Causal cache test: a KV cache prefilled with junk in all future slots
     * must yield identical outputs over the same sequence, because step pos
     * only reads entries 0..pos and writes entry pos itself. */
    float junk_kv_k[2 * 8 * 4];
    float junk_kv_v[2 * 8 * 4];
    for (int i = 0; i < kv_size; ++i) {
        junk_kv_k[i] = 1.0e6f;
        junk_kv_v[i] = -1.0e6f;
    }
    float junk_scratch[4 * 8 + 8 + 16];
    for (int pos = 0; pos < seq_len; ++pos) {
        float x_junk[8];
        memcpy(x_junk, x_tokens[pos], sizeof(x_junk));
        slm_decode_step_dense_f32(x_junk, junk_kv_k, junk_kv_v,
                                  norm1_w, wq, wk, wv, wo, norm2_w,
                                  w_up, w_down, junk_scratch,
                                  d_model, n_heads, head_dim, ffn_hidden,
                                  max_seq_len, pos, 1e-6f, 10000.0f);
        double dj = max_abs_diff(x_junk, clean_out[pos], d_model);
        CHECK(dj == 0.0, "decode pos=%d depends on future kv entries diff=%g",
              pos, dj);
    }
}

int main(void) {
    test_rms_norm();
    test_rope();
    test_quantize_and_matvec();
    test_dense_ffn();
    test_routed_ffn();
    test_decode_step();

    if (g_failures > 0) {
        fprintf(stderr, "test_kernels: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_kernels: all checks passed\n");
    return 0;
}
