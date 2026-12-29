/* slm_model.h — freestanding C11 dense Transformer LM inference engine (plan §1.8).
 *
 * ABI is fixed by tests/spec_native.py.  This header and its implementation
 * must stay free of OS dependencies: only <stdint.h>, <stddef.h>, <stdbool.h>,
 * <math.h> and "slm_kernels.h" are permitted inside native/core/.
 *
 * Dense weight blob format (`SLM1`, little-endian, 64-byte header):
 *   [0..3]    magic  "SLM1"
 *   [4..7]    uint32 version (1)
 *   [8..11]   uint32 flags (0)
 *   [12..15]  int32  n_layers
 *   [16..19]  int32  d_model
 *   [20..23]  int32  n_heads
 *   [24..27]  int32  head_dim
 *   [28..31]  int32  ffn_hidden
 *   [32..35]  int32  vocab_size
 *   [36..39]  int32  context_length
 *   [40..43]  int32  eos_id
 *   [44..47]  float  rms_eps
 *   [48..51]  float  rope_theta
 *   [52..63]  reserved
 *   [64..]    float32 payload in row-major order:
 *             tok_emb (vocab_size, d_model),
 *             per layer: norm1 (d_model), wq/wk/wv/wo (d_model, d_model),
 *                         norm2 (d_model), w_up (ffn_hidden, d_model),
 *                         w_down (d_model, ffn_hidden),
 *             norm_f (d_model).
 */
#ifndef SLM_MODEL_H
#define SLM_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t n_layers;
    int32_t d_model;
    int32_t n_heads;
    int32_t head_dim;
    int32_t ffn_hidden;
    int32_t vocab_size;
    int32_t context_length;
    int32_t eos_id;
    float rms_eps;
    float rope_theta;
} SlmDenseConfig;

/* Validate the 64-byte SLM1 header and payload length against config geometry.
 * Returns 0 on success, negative on error. */
int slm_dense_parse_header(const uint8_t *blob, size_t blob_bytes,
                           SlmDenseConfig *out_cfg, size_t *out_data_offset);

/* Floats needed for either kv_k or kv_v:
 * n_layers * n_heads * context_length * head_dim. */
size_t slm_dense_kv_floats(const SlmDenseConfig *cfg);

/* Floats needed for the shared decode scratch buffer:
 * 5 * d_model + context_length + ffn_hidden. */
size_t slm_dense_scratch_floats(const SlmDenseConfig *cfg);

/* Run one token through all layers at position pos, updating KV cache and
 * writing vocab_size logits. Returns 0 on success, negative on error. */
int slm_dense_forward_token_f32(const uint8_t *blob, size_t blob_bytes,
                                int32_t token_id, int pos,
                                float *kv_k, float *kv_v,
                                float *scratch, float *out_logits);

/* Prefill prompt tokens at positions 0..prompt_len-1; out_last_logits receives
 * the logits for the final prompt position.  Caller must zero KV cache first. */
int slm_dense_prefill_f32(const uint8_t *blob, size_t blob_bytes,
                          const int32_t *prompt_ids, int prompt_len,
                          float *kv_k, float *kv_v,
                          float *scratch, float *out_last_logits);

/* Sample a token ID in [0, vocab_size).  temperature <= 0 selects greedy argmax
 * (ties broken toward the lowest index).  For temperature > 0, draws from the
 * float64 softmax using a xorshift64* RNG state (zero state is coerced to 1).
 * Returns -1 on invalid arguments. */
int32_t slm_sample_next_token(const float *logits, int vocab_size,
                              float temperature, uint64_t *rng_state,
                              double *work_probs);

/* Prefill prompt_ids, then decode up to max_new_tokens with EOS stopping.
 * out_tokens[0..*out_len-1] holds prompt + generated tokens.  Caller must zero
 * KV cache first.  Returns 0 on success, negative on error. */
int slm_dense_generate_f32(const uint8_t *blob, size_t blob_bytes,
                           const int32_t *prompt_ids, int prompt_len,
                           int max_new_tokens, float temperature,
                           int32_t eos_id, uint64_t *rng_state,
                           float *kv_k, float *kv_v, float *scratch,
                           float *logits_buf, double *work_probs,
                           int32_t *out_tokens, int *out_len);

#ifdef __cplusplus
}
#endif

#endif /* SLM_MODEL_H */
