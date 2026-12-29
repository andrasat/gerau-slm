/* slm_bpe.c — freestanding C11 byte & byte-BPE tokenizer (plan §1.8).
 *
 * Differential parity target: ByteTokenizer / ByteBPETokenizer in
 * src/slm/tokenizer.py as exercised by tests/spec_native.py.
 * No OS dependencies: only the types from slm_bpe.h are used.
 */
#include "slm_bpe.h"

#define SLM_BPE_BASE_VOCAB 259
#define SLM_BPE_PAD_ID 256
#define SLM_BPE_BOS_ID 257
#define SLM_BPE_EOS_ID 258
#define SLM_BPE_HEADER_BYTES 32u

static uint32_t slm_bpe_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t slm_bpe_mix64(uint64_t key) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return h;
}

static uint64_t slm_bpe_pair_key(int32_t a, int32_t b) {
    return ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
}

static int32_t slm_bpe_hash_get(const SlmBpeTable *tbl, int32_t a, int32_t b) {
    uint64_t key = slm_bpe_pair_key(a, b);
    int32_t mask = tbl->hash_cap - 1;
    int32_t slot = (int32_t)(slm_bpe_mix64(key) & (uint64_t)mask);
    for (int32_t probe = 0; probe < tbl->hash_cap; ++probe) {
        int32_t val = tbl->hash_vals[slot];
        if (val < 0) {
            return -1;
        }
        if (tbl->hash_keys[slot] == key) {
            return val;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

/* Returns 0 on insert, -1 on duplicate key or full table. */
static int slm_bpe_hash_put(uint64_t *keys, int32_t *vals, int32_t cap,
                            int32_t a, int32_t b, int32_t value) {
    uint64_t key = slm_bpe_pair_key(a, b);
    int32_t mask = cap - 1;
    int32_t slot = (int32_t)(slm_bpe_mix64(key) & (uint64_t)mask);
    for (int32_t probe = 0; probe < cap; ++probe) {
        if (vals[slot] < 0) {
            keys[slot] = key;
            vals[slot] = value;
            return 0;
        }
        if (keys[slot] == key) {
            return -1;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

int slm_bpe_init(SlmBpeTable *tbl, const uint8_t *blob, size_t blob_bytes,
                 uint64_t *hash_keys, int32_t *hash_vals, int32_t hash_cap) {
    if (tbl == NULL || blob == NULL || hash_keys == NULL || hash_vals == NULL) {
        return SLM_BPE_ERR_ARG;
    }
    if (blob_bytes < SLM_BPE_HEADER_BYTES) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (blob[0] != (uint8_t)'S' || blob[1] != (uint8_t)'L' ||
        blob[2] != (uint8_t)'M' || blob[3] != (uint8_t)'T') {
        return SLM_BPE_ERR_FORMAT;
    }

    uint32_t version = slm_bpe_read_le32(blob + 4);
    uint32_t vocab_size = slm_bpe_read_le32(blob + 8);
    uint32_t pad_id = slm_bpe_read_le32(blob + 12);
    uint32_t bos_id = slm_bpe_read_le32(blob + 16);
    uint32_t eos_id = slm_bpe_read_le32(blob + 20);
    uint32_t n_merges = slm_bpe_read_le32(blob + 24);
    uint32_t reserved = slm_bpe_read_le32(blob + 28);

    if (version != 1u) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (reserved != 0u) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (vocab_size < (uint32_t)SLM_BPE_BASE_VOCAB || vocab_size > 0x7FFFFFFFu) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (pad_id != (uint32_t)SLM_BPE_PAD_ID || bos_id != (uint32_t)SLM_BPE_BOS_ID ||
        eos_id != (uint32_t)SLM_BPE_EOS_ID) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (n_merges != vocab_size - (uint32_t)SLM_BPE_BASE_VOCAB) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (n_merges > 0x7FFFFFFFu) {
        return SLM_BPE_ERR_FORMAT;
    }
    uint64_t expected_bytes =
        (uint64_t)SLM_BPE_HEADER_BYTES + 8ULL * (uint64_t)n_merges;
    if ((uint64_t)blob_bytes != expected_bytes) {
        return SLM_BPE_ERR_FORMAT;
    }
    if (hash_cap < 16 || (hash_cap & (hash_cap - 1)) != 0) {
        return SLM_BPE_ERR_FORMAT;
    }
    if ((uint64_t)hash_cap < 2ULL * (uint64_t)n_merges + 8ULL) {
        return SLM_BPE_ERR_FORMAT;
    }

    for (int32_t i = 0; i < hash_cap; ++i) {
        hash_vals[i] = -1;
    }

    for (uint32_t i = 0; i < n_merges; ++i) {
        size_t off = SLM_BPE_HEADER_BYTES + 8u * (size_t)i;
        uint32_t ua = slm_bpe_read_le32(blob + off);
        uint32_t ub = slm_bpe_read_le32(blob + off + 4u);
        if (ua > 0x7FFFFFFFu || ub > 0x7FFFFFFFu) {
            return SLM_BPE_ERR_FORMAT;
        }
        int32_t a = (int32_t)ua;
        int32_t b = (int32_t)ub;
        int32_t new_id = SLM_BPE_BASE_VOCAB + (int32_t)i;
        if (a < 0 || b < 0 || a >= new_id || b >= new_id) {
            return SLM_BPE_ERR_FORMAT;
        }
        if (a == SLM_BPE_PAD_ID || a == SLM_BPE_BOS_ID || a == SLM_BPE_EOS_ID ||
            b == SLM_BPE_PAD_ID || b == SLM_BPE_BOS_ID || b == SLM_BPE_EOS_ID) {
            return SLM_BPE_ERR_FORMAT;
        }
        if (slm_bpe_hash_put(hash_keys, hash_vals, hash_cap, a, b,
                             (int32_t)i) != 0) {
            return SLM_BPE_ERR_FORMAT;
        }
    }

    tbl->vocab_size = (int32_t)vocab_size;
    tbl->pad_id = (int32_t)pad_id;
    tbl->bos_id = (int32_t)bos_id;
    tbl->eos_id = (int32_t)eos_id;
    tbl->n_merges = (int32_t)n_merges;
    tbl->hash_cap = hash_cap;
    /* Pointer for ABI compatibility; internal reads go through uint8_t bytes
     * so an unaligned blob is still safe. */
    tbl->merges = (const int32_t *)(const void *)(blob + SLM_BPE_HEADER_BYTES);
    tbl->hash_keys = hash_keys;
    tbl->hash_vals = hash_vals;
    return SLM_BPE_OK;
}

/* ---- UTF-8 + pretokenization (matches _PRETOKENIZE_RE) ---- */

static size_t slm_bpe_utf8_decode(const uint8_t *s, size_t len, uint32_t *out_cp) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu && len >= 2) {
        uint8_t b1 = s[1];
        if ((b1 & 0xC0u) == 0x80u) {
            *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            return 2;
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && len >= 3) {
        uint8_t b1 = s[1];
        uint8_t b2 = s[2];
        bool ok1 = (b1 & 0xC0u) == 0x80u;
        if (b0 == 0xE0u) {
            ok1 = (b1 >= 0xA0u && b1 <= 0xBFu);
        } else if (b0 == 0xEDu) {
            ok1 = (b1 >= 0x80u && b1 <= 0x9Fu);
        }
        if (ok1 && (b2 & 0xC0u) == 0x80u) {
            *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                      ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            return 3;
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && len >= 4) {
        uint8_t b1 = s[1];
        uint8_t b2 = s[2];
        uint8_t b3 = s[3];
        bool ok1 = (b1 & 0xC0u) == 0x80u;
        if (b0 == 0xF0u) {
            ok1 = (b1 >= 0x90u && b1 <= 0xBFu);
        } else if (b0 == 0xF4u) {
            ok1 = (b1 >= 0x80u && b1 <= 0x8Fu);
        }
        if (ok1 && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            *out_cp = ((uint32_t)(b0 & 0x07u) << 18) |
                      ((uint32_t)(b1 & 0x3Fu) << 12) |
                      ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
            return 4;
        }
    }
    /* Invalid UTF-8: consume a single raw byte. */
    *out_cp = b0;
    return 1;
}

static bool slm_bpe_is_digit(uint32_t cp) {
    return cp >= (uint32_t)'0' && cp <= (uint32_t)'9';
}

/* Unicode whitespace matching Python's regex \s. */
static bool slm_bpe_is_space(uint32_t cp) {
    if (cp == 0x20u || cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu ||
        cp == 0x3000u) {
        return true;
    }
    if (cp >= 0x09u && cp <= 0x0Du) {
        return true;
    }
    if (cp >= 0x1Cu && cp <= 0x1Fu) {
        return true;
    }
    if (cp >= 0x2000u && cp <= 0x200Au) {
        return true;
    }
    return false;
}

/* [^\W\d_] in Python's Unicode regex: letters, excluding digits and '_'. */
static bool slm_bpe_is_word(uint32_t cp) {
    if ((cp >= (uint32_t)'A' && cp <= (uint32_t)'Z') ||
        (cp >= (uint32_t)'a' && cp <= (uint32_t)'z')) {
        return true;
    }
    /* Latin-1 non-decimal numeric/letter chars: ª ² ³ µ ¹ º ¼ ½ ¾ */
    if (cp == 0xAAu || cp == 0xB2u || cp == 0xB3u || cp == 0xB5u ||
        cp == 0xB9u || cp == 0xBAu || cp == 0xBCu || cp == 0xBDu ||
        cp == 0xBEu) {
        return true;
    }
    if (cp >= 0xC0u && cp <= 0x24Fu && cp != 0xD7u && cp != 0xF7u) {
        return true;
    }
    return false;
}

/* ---- Encode helpers ---- */

static int slm_bpe_encode_chunk(const SlmBpeTable *tbl, const uint8_t *chunk,
                                size_t chunk_len, int32_t *out_ids, int max_ids,
                                int *out_count, int32_t *chunk_work,
                                int chunk_work_cap) {
    if (chunk_len == 0) {
        return SLM_BPE_OK;
    }
    if (chunk_len > (size_t)chunk_work_cap) {
        return SLM_BPE_ERR_NOSPACE;
    }
    int n = (int)chunk_len;
    if (tbl->n_merges <= 0) {
        if (n > max_ids - *out_count) {
            return SLM_BPE_ERR_NOSPACE;
        }
        for (int i = 0; i < n; ++i) {
            out_ids[(*out_count)++] = (int32_t)chunk[i];
        }
        return SLM_BPE_OK;
    }
    if (chunk_work == NULL) {
        return SLM_BPE_ERR_ARG;
    }

    for (int i = 0; i < n; ++i) {
        chunk_work[i] = (int32_t)chunk[i];
    }

    while (n > 1) {
        int best_rank = -1;
        int32_t best_a = 0;
        int32_t best_b = 0;
        for (int i = 0; i + 1 < n; ++i) {
            int32_t rank = slm_bpe_hash_get(tbl, chunk_work[i], chunk_work[i + 1]);
            if (rank >= 0 && (best_rank < 0 || rank < best_rank)) {
                best_rank = rank;
                best_a = chunk_work[i];
                best_b = chunk_work[i + 1];
            }
        }
        if (best_rank < 0) {
            break;
        }
        int32_t merged_id = SLM_BPE_BASE_VOCAB + best_rank;
        int write = 0;
        int i = 0;
        while (i < n) {
            if (i + 1 < n && chunk_work[i] == best_a &&
                chunk_work[i + 1] == best_b) {
                chunk_work[write++] = merged_id;
                i += 2;
            } else {
                chunk_work[write++] = chunk_work[i];
                ++i;
            }
        }
        n = write;
    }

    if (n > max_ids - *out_count) {
        return SLM_BPE_ERR_NOSPACE;
    }
    for (int i = 0; i < n; ++i) {
        out_ids[(*out_count)++] = chunk_work[i];
    }
    return SLM_BPE_OK;
}

int slm_bpe_encode(const SlmBpeTable *tbl, const uint8_t *utf8, size_t utf8_len,
                   bool add_bos, bool add_eos, int32_t *out_ids, int max_ids,
                   int *out_len, int32_t *chunk_work, int chunk_work_cap) {
    if (tbl == NULL || out_len == NULL) {
        return SLM_BPE_ERR_ARG;
    }
    if (utf8 == NULL && utf8_len > 0) {
        return SLM_BPE_ERR_ARG;
    }
    if (out_ids == NULL && max_ids > 0) {
        return SLM_BPE_ERR_ARG;
    }
    if (max_ids < 0 || chunk_work_cap < 0) {
        return SLM_BPE_ERR_ARG;
    }
    *out_len = 0;

    /* Zero-merge byte tokenizer: no chunking or chunk_work buffer needed. */
    if (tbl->n_merges == 0) {
        if (utf8_len > (size_t)max_ids) {
            return SLM_BPE_ERR_NOSPACE;
        }
        size_t total = utf8_len + (add_bos ? 1u : 0u) + (add_eos ? 1u : 0u);
        if (total > (size_t)max_ids) {
            return SLM_BPE_ERR_NOSPACE;
        }
        int out_count = 0;
        if (add_bos) {
            out_ids[out_count++] = tbl->bos_id;
        }
        for (size_t i = 0; i < utf8_len; ++i) {
            out_ids[out_count++] = (int32_t)utf8[i];
        }
        if (add_eos) {
            out_ids[out_count++] = tbl->eos_id;
        }
        *out_len = out_count;
        return SLM_BPE_OK;
    }

    int out_count = 0;
    int rc = SLM_BPE_OK;

    if (add_bos) {
        if (out_count >= max_ids) {
            return SLM_BPE_ERR_NOSPACE;
        }
        out_ids[out_count++] = tbl->bos_id;
    }

    size_t pos = 0;
    while (pos < utf8_len) {
        size_t chunk_start = pos;
        uint32_t cp = 0;
        size_t cp_len = slm_bpe_utf8_decode(utf8 + pos, utf8_len - pos, &cp);

        bool handled = false;
        if (cp == (uint32_t)' ' && pos + cp_len < utf8_len) {
            uint32_t next_cp = 0;
            (void)slm_bpe_utf8_decode(utf8 + pos + cp_len,
                                      utf8_len - pos - cp_len, &next_cp);
            if (slm_bpe_is_word(next_cp)) {
                pos += cp_len;
                while (pos < utf8_len) {
                    uint32_t c2 = 0;
                    size_t l2 = slm_bpe_utf8_decode(utf8 + pos, utf8_len - pos, &c2);
                    if (!slm_bpe_is_word(c2)) {
                        break;
                    }
                    pos += l2;
                }
                handled = true;
            } else if (slm_bpe_is_digit(next_cp)) {
                pos += cp_len;
                while (pos < utf8_len) {
                    uint32_t c2 = 0;
                    size_t l2 = slm_bpe_utf8_decode(utf8 + pos, utf8_len - pos, &c2);
                    if (!slm_bpe_is_digit(c2)) {
                        break;
                    }
                    pos += l2;
                }
                handled = true;
            }
        }
        if (!handled) {
            if (slm_bpe_is_word(cp)) {
                while (pos < utf8_len) {
                    uint32_t c2 = 0;
                    size_t l2 = slm_bpe_utf8_decode(utf8 + pos, utf8_len - pos, &c2);
                    if (!slm_bpe_is_word(c2)) {
                        break;
                    }
                    pos += l2;
                }
            } else if (slm_bpe_is_digit(cp)) {
                while (pos < utf8_len) {
                    uint32_t c2 = 0;
                    size_t l2 = slm_bpe_utf8_decode(utf8 + pos, utf8_len - pos, &c2);
                    if (!slm_bpe_is_digit(c2)) {
                        break;
                    }
                    pos += l2;
                }
            } else if (slm_bpe_is_space(cp)) {
                while (pos < utf8_len) {
                    uint32_t c2 = 0;
                    size_t l2 = slm_bpe_utf8_decode(utf8 + pos, utf8_len - pos, &c2);
                    if (!slm_bpe_is_space(c2)) {
                        break;
                    }
                    pos += l2;
                }
            } else {
                pos += cp_len;
            }
        }

        size_t chunk_len = pos - chunk_start;
        rc = slm_bpe_encode_chunk(tbl, utf8 + chunk_start, chunk_len, out_ids,
                                  max_ids, &out_count, chunk_work,
                                  chunk_work_cap);
        if (rc != SLM_BPE_OK) {
            *out_len = 0;
            return rc;
        }
    }

    if (add_eos) {
        if (out_count >= max_ids) {
            *out_len = 0;
            return SLM_BPE_ERR_NOSPACE;
        }
        out_ids[out_count++] = tbl->eos_id;
    }

    *out_len = out_count;
    return SLM_BPE_OK;
}

int slm_bpe_decode(const SlmBpeTable *tbl, const int32_t *ids, int n_ids,
                   bool skip_special, uint8_t *out_bytes, size_t max_bytes,
                   size_t *out_len, int32_t *stack_work, int stack_cap) {
    if (tbl == NULL || out_len == NULL) {
        return SLM_BPE_ERR_ARG;
    }
    if (ids == NULL && n_ids > 0) {
        return SLM_BPE_ERR_ARG;
    }
    if (out_bytes == NULL && max_bytes > 0) {
        return SLM_BPE_ERR_ARG;
    }
    if (n_ids < 0) {
        return SLM_BPE_ERR_ARG;
    }
    *out_len = 0;

    const uint8_t *merge_bytes =
        (const uint8_t *)(const void *)tbl->merges;
    size_t out_pos = 0;

    for (int i = 0; i < n_ids; ++i) {
        int32_t id = ids[i];
        if (id >= SLM_BPE_PAD_ID && id <= SLM_BPE_EOS_ID) {
            if (skip_special) {
                continue;
            }
            return SLM_BPE_ERR_FORMAT;
        }
        if (id < 0 || id >= tbl->vocab_size) {
            return SLM_BPE_ERR_FORMAT;
        }
        if (id < SLM_BPE_PAD_ID) {
            if (out_pos >= max_bytes) {
                return SLM_BPE_ERR_NOSPACE;
            }
            out_bytes[out_pos++] = (uint8_t)id;
            continue;
        }

        /* BPE token id >= 259: expand iteratively with an explicit stack. */
        if (stack_work == NULL || stack_cap <= 0) {
            return SLM_BPE_ERR_ARG;
        }
        int sp = 0;
        stack_work[sp++] = id;
        while (sp > 0) {
            int32_t tok = stack_work[--sp];
            if (tok < SLM_BPE_PAD_ID) {
                if (out_pos >= max_bytes) {
                    return SLM_BPE_ERR_NOSPACE;
                }
                out_bytes[out_pos++] = (uint8_t)tok;
            } else if (tok <= SLM_BPE_EOS_ID) {
                if (!skip_special) {
                    return SLM_BPE_ERR_FORMAT;
                }
            } else {
                if (tok >= tbl->vocab_size) {
                    return SLM_BPE_ERR_FORMAT;
                }
                size_t idx = (size_t)(tok - SLM_BPE_BASE_VOCAB);
                int32_t left = (int32_t)slm_bpe_read_le32(merge_bytes + 8u * idx);
                int32_t right =
                    (int32_t)slm_bpe_read_le32(merge_bytes + 8u * idx + 4u);
                if (sp > stack_cap - 2) {
                    return SLM_BPE_ERR_NOSPACE;
                }
                stack_work[sp++] = right;
                stack_work[sp++] = left;
            }
        }
    }

    *out_len = out_pos;
    return SLM_BPE_OK;
}
