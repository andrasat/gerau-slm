/* slm_kernels.h — freestanding C11 inference microkernels (plan §1.8).
 *
 * ABI is fixed by tests/spec_native.py.  This header and its implementation
 * must stay free of OS dependencies: only <stdint.h>, <stddef.h>, <math.h>,
 * <stdbool.h> are permitted inside native/core/.
 */
#ifndef SLM_KERNELS_H
#define SLM_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps) */
void slm_rms_norm_f32(float *out, const float *x, const float *weight, int dim, float eps);

/* In-place rotate-half RoPE on vec laid out (n_heads, head_dim) at position pos. */
void slm_rope_apply_f32(float *vec, int n_heads, int head_dim, int pos, float theta);

/* Symmetric per-row int8 quantization: x_q = clamp(nearbyint(x / scale), -127, 127). */
void slm_quantize_row_i8(int8_t *x_q, float *x_scale, const float *x, int dim);

/* out[r] = dot(W[r], x); W is row-major (out_dim, in_dim). */
void slm_matvec_f32(float *out, const float *W, const float *x, int out_dim, int in_dim);

/* out[r] = dot(W_q[r], x_q) * (x_scale * w_scale[r]); per-row scales. */
void slm_matvec_i8(float *out, const int8_t *W_q, const float *w_scale,
                   const int8_t *x_q, float x_scale, int out_dim, int in_dim);

/* out = w_down @ gelu(w_up @ x). scratch: ffn_hidden floats. */
void slm_dense_ffn_f32(float *out, const float *x, const float *w_up,
                       const float *w_down, float *scratch,
                       int d_model, int ffn_hidden);

/* int8 dense FFN with dynamic per-token activation quantization.
 * scratch_f32: ffn_hidden floats; scratch_i8: max(d_model, ffn_hidden) int8. */
void slm_dense_ffn_i8(float *out, const float *x,
                      const int8_t *w_up_q, const float *w_up_scale,
                      const int8_t *w_down_q, const float *w_down_scale,
                      float *scratch_f32, int8_t *scratch_i8,
                      int d_model, int ffn_hidden);

/* Learned-router top-k FFN (fp32).
 * w_router: (n_experts, d_model); w_up: (n_experts, expert_hidden, d_model);
 * w_down: (n_experts, d_model, expert_hidden).
 * scratch: n_experts + expert_hidden + d_model floats. */
void slm_routed_ffn_f32(float *out, const float *x, const float *w_router,
                        const float *w_up, const float *w_down, float *scratch,
                        int d_model, int expert_hidden, int n_experts, int top_k,
                        int32_t *out_indices, float *out_gates);

/* Learned-router top-k FFN (int8 expert weights, fp32 router, dynamic int8 acts).
 * scratch_f32: n_experts + expert_hidden + d_model floats;
 * scratch_i8: max(d_model, expert_hidden) int8. */
void slm_routed_ffn_i8(float *out, const float *x, const float *w_router,
                       const int8_t *w_up_q, const float *w_up_scale,
                       const int8_t *w_down_q, const float *w_down_scale,
                       float *scratch_f32, int8_t *scratch_i8,
                       int d_model, int expert_hidden, int n_experts, int top_k,
                       int32_t *out_indices, float *out_gates);

/* Single-token decode step for one dense TransformerBlock at position pos.
 * kv_k / kv_v layout: (n_heads, max_seq_len, head_dim), i.e.
 * ((h * max_seq_len + pos) * head_dim + d).
 * scratch: 4 * d_model + max_seq_len + ffn_hidden floats. */
void slm_decode_step_dense_f32(float *x_inout, float *kv_k, float *kv_v,
                               const float *norm1_w,
                               const float *wq, const float *wk, const float *wv,
                               const float *wo, const float *norm2_w,
                               const float *w_up, const float *w_down,
                               float *scratch,
                               int d_model, int n_heads, int head_dim,
                               int ffn_hidden, int max_seq_len, int pos,
                               float rms_eps, float rope_theta);

#ifdef __cplusplus
}
#endif

#endif /* SLM_KERNELS_H */
