/* slm_bpe.h — freestanding C11 byte & byte-BPE tokenizer (plan §1.8).
 *
 * ABI is fixed by tests/spec_native.py; differential parity targets Python
 * ByteTokenizer / ByteBPETokenizer in src/slm/tokenizer.py.
 *
 * Freestanding rule: only <stdint.h>, <stddef.h>, <stdbool.h> may be
 * included in this header or its implementation.
 */
#ifndef SLM_BPE_H
#define SLM_BPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes (0 = success, negative = error). */
#define SLM_BPE_OK 0
#define SLM_BPE_ERR_ARG (-1)
#define SLM_BPE_ERR_FORMAT (-2)
#define SLM_BPE_ERR_NOSPACE (-3)

/* Parsed view of an SLMT tokenizer blob:
 *   header (32 bytes, little-endian):
 *     [0..3]   magic "SLMT"
 *     [4..7]   version (1)
 *     [8..11]  vocab_size (>= 259)
 *     [12..15] pad_id (256)
 *     [16..19] bos_id (257)
 *     [20..23] eos_id (258)
 *     [24..27] n_merges (== vocab_size - 259)
 *     [28..31] reserved (0)
 *   payload: n_merges pairs of little-endian int32 (a, b).
 *
 * merges points into the blob at byte offset 32; encode/decode access it
 * through byte reads so unaligned blobs are handled safely.
 * hash_keys/hash_vals are a caller-provided open-addressing table of length
 * hash_cap (power of two >= 2 * n_merges + 8).  Empty slots have
 * hash_vals[slot] == -1; a full key is (((uint64) a) << 32) | b and the
 * value is the merge rank.
 */
typedef struct {
    int32_t vocab_size;
    int32_t pad_id;
    int32_t bos_id;
    int32_t eos_id;
    int32_t n_merges;
    int32_t hash_cap;
    const int32_t *merges;
    uint64_t *hash_keys;
    int32_t *hash_vals;
} SlmBpeTable;

/* Validate the SLMT blob, fill hash_keys/hash_vals, and populate tbl. */
int slm_bpe_init(SlmBpeTable *tbl, const uint8_t *blob, size_t blob_bytes,
                 uint64_t *hash_keys, int32_t *hash_vals, int32_t hash_cap);

/* Pretokenize UTF-8 and greedily apply BPE merges, appending optional
 * BOS/EOS.  chunk_work holds up to chunk_work_cap int32 token slots used to
 * merge one pretokenized chunk at a time. */
int slm_bpe_encode(const SlmBpeTable *tbl, const uint8_t *utf8, size_t utf8_len,
                   bool add_bos, bool add_eos, int32_t *out_ids, int max_ids,
                   int *out_len, int32_t *chunk_work, int chunk_work_cap);

/* Expand token IDs back to raw bytes using stack_work (stack_cap int32 slots)
 * as an explicit LIFO stack.  Special IDs are skipped when skip_special. */
int slm_bpe_decode(const SlmBpeTable *tbl, const int32_t *ids, int n_ids,
                   bool skip_special, uint8_t *out_bytes, size_t max_bytes,
                   size_t *out_len, int32_t *stack_work, int stack_cap);

#ifdef __cplusplus
}
#endif

#endif /* SLM_BPE_H */
