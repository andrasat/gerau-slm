/* slm_cli.c — platform CLI for the dense SLM inference core (Step 5b).
 *
 * Loads an SLM1 dense weight blob and an optional SLMT tokenizer blob, runs
 * prefill + greedy/sampled decoding, and prints token IDs plus optional text.
 * With --bench it also measures prefill+decode latency (dev-only numbers).
 *
 * Platform code: stdio/stdlib/time are allowed here; the core stays
 * freestanding.
 */
#define _POSIX_C_SOURCE 200809L

#include "slm_bpe.h"
#include "slm_model.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *weights_path;
    const char *tokenizer_path;
    const char *prompt_text;
    const char *prompt_ids_str;
    int has_prompt;
    int has_prompt_ids;
    int max_new_tokens;
    double temperature;
    uint64_t seed;
    int has_eos_id;
    int eos_id;
    int bench;
    int json;
} CliOptions;

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --weights <model.slm1> (--prompt <str> | --prompt-ids <csv>)\n"
            "          [--tokenizer <tok.slmt>] [--max-new-tokens N] [--temperature F]\n"
            "          [--seed U64] [--eos-id N] [--bench] [--json]\n"
            "  --weights          required SLM1 dense weight file\n"
            "  --tokenizer        SLMT tokenizer file; required with --prompt\n"
            "  --prompt           prompt text (encoded with the tokenizer)\n"
            "  --prompt-ids       comma-separated prompt token IDs (mutually exclusive)\n"
            "  --max-new-tokens   tokens to generate (default 32)\n"
            "  --temperature      sampling temperature (default 0.0 = greedy)\n"
            "  --seed             RNG seed (default 1)\n"
            "  --eos-id           EOS override; default is header eos_id, -1 disables\n"
            "  --bench            dev-only 5 warmup + 20 measured prefill+decode runs\n"
            "  --json             compact single-line JSON output\n",
            prog);
}

/* ------------------------------------------------------------------------- */
/* Argument and file helpers                                                  */
/* ------------------------------------------------------------------------- */

static int parse_long_arg(const char *s, long lo, long hi, long *out) {
    if (s == NULL || *s == '\0' || isspace((unsigned char)s[0])) {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        return 0;
    }
    *out = v;
    return 1;
}

static int parse_u64_arg(const char *s, uint64_t *out) {
    if (s == NULL || *s == '\0' || isspace((unsigned char)s[0]) ||
        s[0] == '+' || s[0] == '-') {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return 0;
    }
    *out = (uint64_t)v;
    return 1;
}

static int parse_double_arg(const char *s, double *out) {
    if (s == NULL || *s == '\0' || isspace((unsigned char)s[0])) {
        return 0;
    }
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) {
        return 0;
    }
    *out = v;
    return 1;
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int read_file(const char *path, uint8_t **out_buf, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "slm_cli: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "slm_cli: cannot seek %s\n", path);
        fclose(f);
        return -1;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fprintf(stderr, "slm_cli: cannot size %s\n", path);
        fclose(f);
        return -1;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "slm_cli: cannot rewind %s\n", path);
        fclose(f);
        return -1;
    }
    size_t n = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(n > 0 ? n : 1u);
    if (buf == NULL) {
        fprintf(stderr, "slm_cli: out of memory reading %s\n", path);
        fclose(f);
        return -1;
    }
    if (n > 0) {
        size_t got = fread(buf, 1, n, f);
        if (got != n) {
            fprintf(stderr, "slm_cli: short read on %s\n", path);
            free(buf);
            fclose(f);
            return -1;
        }
    }
    if (fclose(f) != 0) {
        fprintf(stderr, "slm_cli: failed to close %s\n", path);
        free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = n;
    return 0;
}

/* Load and validate an SLMT tokenizer.  On success all out pointers are owned
 * by the caller (and must be freed together). */
static int load_tokenizer(const char *path, uint8_t **out_blob,
                          size_t *out_bytes, uint64_t **out_keys,
                          int32_t **out_vals, SlmBpeTable *out_tbl) {
    uint8_t *blob = NULL;
    size_t len = 0;
    if (read_file(path, &blob, &len) != 0) {
        return -1;
    }

    uint64_t hash_cap = 16;
    if (len >= 32u) {
        uint32_t n_merges_hdr = read_u32_le(blob + 24);
        uint64_t expected = 32ULL + 8ULL * (uint64_t)n_merges_hdr;
        if ((uint64_t)len == expected) {
            uint64_t need = 2ULL * (uint64_t)n_merges_hdr + 8ULL;
            while (hash_cap < need) {
                if (hash_cap >= (1ULL << 30)) {
                    fprintf(stderr, "slm_cli: tokenizer too large: %s\n", path);
                    free(blob);
                    return -1;
                }
                hash_cap *= 2;
            }
        }
    }

    uint64_t *keys = (uint64_t *)calloc((size_t)hash_cap, sizeof(uint64_t));
    int32_t *vals = (int32_t *)malloc((size_t)hash_cap * sizeof(int32_t));
    if (keys == NULL || vals == NULL) {
        fprintf(stderr, "slm_cli: out of memory loading tokenizer\n");
        free(blob);
        free(keys);
        free(vals);
        return -1;
    }
    int rc = slm_bpe_init(out_tbl, blob, len, keys, vals, (int32_t)hash_cap);
    if (rc != SLM_BPE_OK) {
        fprintf(stderr, "slm_cli: invalid SLMT tokenizer (rc=%d): %s\n", rc, path);
        free(blob);
        free(keys);
        free(vals);
        return -1;
    }
    *out_blob = blob;
    *out_bytes = len;
    *out_keys = keys;
    *out_vals = vals;
    return 0;
}

static int parse_prompt_ids(const char *s, int32_t vocab_size, int32_t **out_ids,
                            int *out_len) {
    if (s == NULL || *s == '\0') {
        return 0;
    }
    size_t cap = 1;
    for (const char *p = s; *p != '\0'; ++p) {
        if (*p == ',') {
            cap++;
        }
    }
    int32_t *ids = (int32_t *)malloc(cap * sizeof(int32_t));
    if (ids == NULL) {
        return 0;
    }
    size_t n = 0;
    const char *p = s;
    for (;;) {
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        const char *start = p;
        while (*p != '\0' && *p != ',') {
            p++;
        }
        const char *endp = p;
        while (endp > start && (endp[-1] == ' ' || endp[-1] == '\t')) {
            endp--;
        }
        if (endp == start) {
            free(ids);
            return 0;
        }
        size_t len = (size_t)(endp - start);
        if (len >= 32u) {
            free(ids);
            return 0;
        }
        char numbuf[32];
        memcpy(numbuf, start, len);
        numbuf[len] = '\0';
        long v = 0;
        if (!parse_long_arg(numbuf, 0, (long)vocab_size - 1L, &v)) {
            free(ids);
            return 0;
        }
        ids[n++] = (int32_t)v;
        if (*p == ',') {
            p++;
            continue;
        }
        break;
    }
    if (n == 0) {
        free(ids);
        return 0;
    }
    *out_ids = ids;
    *out_len = (int)n;
    return 1;
}

/* Decode token IDs to raw bytes, growing the output buffer on NOSPACE. */
static int decode_ids(const SlmBpeTable *tbl, const int32_t *ids, int n_ids,
                      uint8_t **out_bytes, size_t *out_len) {
    int32_t stack_cap = tbl->n_merges * 2 + 16;
    if (stack_cap < 16) {
        stack_cap = 16;
    }
    int32_t *stack = (int32_t *)malloc((size_t)stack_cap * sizeof(int32_t));
    if (stack == NULL) {
        return -1;
    }
    const size_t max_cap = (size_t)64u << 20;
    size_t cap = 256u;
    if (n_ids > 0) {
        size_t guess = (size_t)n_ids * 8u + 64u;
        if (guess > cap) {
            cap = guess;
        }
    }
    if (cap > max_cap) {
        cap = max_cap;
    }
    for (;;) {
        uint8_t *buf = (uint8_t *)malloc(cap);
        if (buf == NULL) {
            free(stack);
            return -1;
        }
        size_t len = 0;
        int rc = slm_bpe_decode(tbl, ids, n_ids, true, buf, cap, &len, stack,
                                stack_cap);
        if (rc == SLM_BPE_OK) {
            free(stack);
            *out_bytes = buf;
            *out_len = len;
            return 0;
        }
        free(buf);
        if (rc == SLM_BPE_ERR_NOSPACE && cap < max_cap) {
            cap *= 2;
            if (cap > max_cap) {
                cap = max_cap;
            }
            continue;
        }
        free(stack);
        return -1;
    }
}

/* ------------------------------------------------------------------------- */
/* JSON string escaping (valid UTF-8 out; invalid bytes become \ufffd)        */
/* ------------------------------------------------------------------------- */

static size_t utf8_seq_len(const uint8_t *s, size_t len) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (len >= 2 && (s[1] & 0xC0u) == 0x80u) {
            return 2;
        }
        return 0;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (len < 3 || (s[2] & 0xC0u) != 0x80u) {
            return 0;
        }
        uint8_t b1 = s[1];
        if (b0 == 0xE0u) {
            if (b1 < 0xA0u || b1 > 0xBFu) {
                return 0;
            }
        } else if (b0 == 0xEDu) {
            if (b1 < 0x80u || b1 > 0x9Fu) {
                return 0;
            }
        } else if ((b1 & 0xC0u) != 0x80u) {
            return 0;
        }
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (len < 4 || (s[2] & 0xC0u) != 0x80u || (s[3] & 0xC0u) != 0x80u) {
            return 0;
        }
        uint8_t b1 = s[1];
        if (b0 == 0xF0u) {
            if (b1 < 0x90u || b1 > 0xBFu) {
                return 0;
            }
        } else if (b0 == 0xF4u) {
            if (b1 < 0x80u || b1 > 0x8Fu) {
                return 0;
            }
        } else if ((b1 & 0xC0u) != 0x80u) {
            return 0;
        }
        return 4;
    }
    return 0;
}

static void print_json_escaped(const uint8_t *bytes, size_t n) {
    putchar('"');
    size_t i = 0;
    while (i < n) {
        uint8_t b = bytes[i];
        switch (b) {
        case '"':
            fputs("\\\"", stdout);
            i++;
            break;
        case '\\':
            fputs("\\\\", stdout);
            i++;
            break;
        case '\b':
            fputs("\\b", stdout);
            i++;
            break;
        case '\f':
            fputs("\\f", stdout);
            i++;
            break;
        case '\n':
            fputs("\\n", stdout);
            i++;
            break;
        case '\r':
            fputs("\\r", stdout);
            i++;
            break;
        case '\t':
            fputs("\\t", stdout);
            i++;
            break;
        default:
            if (b < 0x20u || b == 0x7Fu) {
                printf("\\u%04x", (unsigned)b);
                i++;
            } else if (b < 0x80u) {
                putchar((int)b);
                i++;
            } else {
                size_t seq = utf8_seq_len(bytes + i, n - i);
                if (seq > 0) {
                    fwrite(bytes + i, 1, seq, stdout);
                    i += seq;
                } else {
                    fputs("\\ufffd", stdout);
                    i++;
                }
            }
            break;
        }
    }
    putchar('"');
}

static void print_i32_array(const int32_t *ids, int n) {
    putchar('[');
    for (int i = 0; i < n; ++i) {
        printf("%s%d", i == 0 ? "" : ",", (int)ids[i]);
    }
    putchar(']');
}

/* ------------------------------------------------------------------------- */
/* Dev-only benchmark                                                         */
/* ------------------------------------------------------------------------- */

typedef struct {
    int warmup;
    int runs;
    double ttft_ms_median;
    double ttft_ms_p95;
    double decode_tok_s_median;
    double decode_tok_s_p95;
    size_t weights_bytes;
    size_t kv_bytes;
} BenchStats;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) {
        return -1;
    }
    if (da > db) {
        return 1;
    }
    return 0;
}

static double percentile_sorted(const double *sorted, int n, double q) {
    if (n <= 0) {
        return 0.0;
    }
    if (n == 1) {
        return sorted[0];
    }
    double idx = (q / 100.0) * (double)(n - 1);
    int lo = (int)floor(idx);
    int hi = (int)ceil(idx);
    if (lo < 0) {
        lo = 0;
    }
    if (hi >= n) {
        hi = n - 1;
    }
    double frac = idx - (double)lo;
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

/* Run 5 warmup + 20 measured prefill+decode iterations.  Decode uses greedy
 * sampling with EOS stopping disabled so every run decodes the same token
 * count.  Timings are dev-only. */
static int run_bench(const uint8_t *weights, size_t weights_bytes,
                     const SlmDenseConfig *cfg, const int32_t *prompt_ids,
                     int prompt_len, int max_new_tokens, float *kv_k,
                     float *kv_v, float *scratch, float *logits, double *work,
                     BenchStats *stats) {
    const int warmup = 5;
    const int runs = 20;
    size_t kv_n = slm_dense_kv_floats(cfg);
    double *ttft = (double *)malloc((size_t)runs * sizeof(double));
    double *dec_ms = (double *)malloc((size_t)runs * sizeof(double));
    if (ttft == NULL || dec_ms == NULL) {
        free(ttft);
        free(dec_ms);
        return -1;
    }
    int rc = 0;
    for (int r = -warmup; r < runs; ++r) {
        memset(kv_k, 0, kv_n * sizeof(float));
        memset(kv_v, 0, kv_n * sizeof(float));
        uint64_t bench_rng = 1;
        double t0 = now_ms();
        rc = slm_dense_prefill_f32(weights, weights_bytes, prompt_ids, prompt_len,
                                   kv_k, kv_v, scratch, logits);
        if (rc != 0) {
            break;
        }
        int32_t next = slm_sample_next_token(logits, (int)cfg->vocab_size, 0.0f,
                                             &bench_rng, work);
        if (next < 0) {
            rc = -1;
            break;
        }
        double t1 = now_ms();
        /* Match src/slm/bench.py: decode_tokens single-token incremental
         * forwards at positions prompt_len .. prompt_len + max_new_tokens - 1,
         * sampling the next token after each forward. */
        for (int step = 0; step < max_new_tokens; ++step) {
            rc = slm_dense_forward_token_f32(weights, weights_bytes, next,
                                             prompt_len + step, kv_k, kv_v,
                                             scratch, logits);
            if (rc != 0) {
                break;
            }
            next = slm_sample_next_token(logits, (int)cfg->vocab_size, 0.0f,
                                         &bench_rng, work);
            if (next < 0) {
                rc = -1;
                break;
            }
        }
        double t2 = now_ms();
        if (rc != 0) {
            break;
        }
        if (r >= 0) {
            ttft[r] = t1 - t0;
            dec_ms[r] = t2 - t1;
        }
    }
    if (rc == 0) {
        qsort(ttft, (size_t)runs, sizeof(double), cmp_double);
        qsort(dec_ms, (size_t)runs, sizeof(double), cmp_double);
        stats->warmup = warmup;
        stats->runs = runs;
        stats->ttft_ms_median = percentile_sorted(ttft, runs, 50.0);
        stats->ttft_ms_p95 = percentile_sorted(ttft, runs, 95.0);
        double decode_med_ms = percentile_sorted(dec_ms, runs, 50.0);
        /* Throughput from percentiles of the per-run decode latency.  The p95
         * latency gives the slow-tail (~p5) throughput, so decode_tok_s_p95
         * is <= decode_tok_s_median. */
        double decode_p95_ms = percentile_sorted(dec_ms, runs, 95.0);
        stats->decode_tok_s_median =
            decode_med_ms > 0.0
                ? (double)max_new_tokens / (decode_med_ms / 1e3)
                : 0.0;
        stats->decode_tok_s_p95 =
            decode_p95_ms > 0.0
                ? (double)max_new_tokens / (decode_p95_ms / 1e3)
                : 0.0;
        stats->weights_bytes = weights_bytes;
        stats->kv_bytes = 2u * kv_n * sizeof(float);
    }
    free(ttft);
    free(dec_ms);
    return rc == 0 ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* Main                                                                       */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv) {
    CliOptions opt;
    memset(&opt, 0, sizeof(opt));
    opt.max_new_tokens = 32;
    opt.temperature = 0.0;
    opt.seed = 1;
    opt.eos_id = 0;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "--weights") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --weights requires a value\n");
                return 2;
            }
            opt.weights_path = argv[i];
        } else if (strcmp(arg, "--tokenizer") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --tokenizer requires a value\n");
                return 2;
            }
            opt.tokenizer_path = argv[i];
        } else if (strcmp(arg, "--prompt") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --prompt requires a value\n");
                return 2;
            }
            opt.prompt_text = argv[i];
            opt.has_prompt = 1;
        } else if (strcmp(arg, "--prompt-ids") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --prompt-ids requires a value\n");
                return 2;
            }
            opt.prompt_ids_str = argv[i];
            opt.has_prompt_ids = 1;
        } else if (strcmp(arg, "--max-new-tokens") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --max-new-tokens requires a value\n");
                return 2;
            }
            long v = 0;
            if (!parse_long_arg(argv[i], 0, 0x7FFFFFFFL, &v)) {
                fprintf(stderr, "slm_cli: invalid --max-new-tokens: %s\n",
                        argv[i]);
                return 2;
            }
            opt.max_new_tokens = (int)v;
        } else if (strcmp(arg, "--temperature") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --temperature requires a value\n");
                return 2;
            }
            double v = 0.0;
            if (!parse_double_arg(argv[i], &v) || v < 0.0) {
                fprintf(stderr, "slm_cli: invalid --temperature: %s\n", argv[i]);
                return 2;
            }
            opt.temperature = v;
        } else if (strcmp(arg, "--seed") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --seed requires a value\n");
                return 2;
            }
            uint64_t v = 0;
            if (!parse_u64_arg(argv[i], &v)) {
                fprintf(stderr, "slm_cli: invalid --seed: %s\n", argv[i]);
                return 2;
            }
            opt.seed = v;
        } else if (strcmp(arg, "--eos-id") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "slm_cli: --eos-id requires a value\n");
                return 2;
            }
            long v = 0;
            if (!parse_long_arg(argv[i], -1, 0x7FFFFFFFL, &v)) {
                fprintf(stderr, "slm_cli: invalid --eos-id: %s\n", argv[i]);
                return 2;
            }
            opt.eos_id = (int)v;
            opt.has_eos_id = 1;
        } else if (strcmp(arg, "--bench") == 0) {
            opt.bench = 1;
        } else if (strcmp(arg, "--json") == 0) {
            opt.json = 1;
        } else {
            fprintf(stderr, "slm_cli: unknown argument: %s\n", arg);
            usage(argv[0]);
            return 2;
        }
    }

    if (opt.weights_path == NULL) {
        fprintf(stderr, "slm_cli: --weights is required\n");
        usage(argv[0]);
        return 2;
    }
    if (opt.has_prompt && opt.has_prompt_ids) {
        fprintf(stderr, "slm_cli: --prompt and --prompt-ids are mutually exclusive\n");
        return 2;
    }
    if (!opt.has_prompt && !opt.has_prompt_ids) {
        fprintf(stderr, "slm_cli: one of --prompt or --prompt-ids is required\n");
        return 2;
    }
    if (opt.has_prompt && opt.tokenizer_path == NULL) {
        fprintf(stderr, "slm_cli: --tokenizer is required with --prompt\n");
        return 2;
    }
    if (opt.bench && opt.max_new_tokens < 1) {
        fprintf(stderr, "slm_cli: --bench requires --max-new-tokens >= 1\n");
        return 2;
    }

    int exit_code = 0;
    uint8_t *weights = NULL;
    size_t weights_bytes = 0;
    uint8_t *tok_blob = NULL;
    size_t tok_bytes = 0;
    uint64_t *tok_keys = NULL;
    int32_t *tok_vals = NULL;
    SlmBpeTable bpe_tbl;
    memset(&bpe_tbl, 0, sizeof(bpe_tbl));
    int have_tok = 0;
    int32_t *prompt_ids = NULL;
    int prompt_len = 0;
    float *kv_k = NULL;
    float *kv_v = NULL;
    float *scratch = NULL;
    float *logits = NULL;
    double *work = NULL;
    int32_t *out_tokens = NULL;
    uint8_t *text_buf = NULL;
    size_t text_len = 0;
    BenchStats stats;
    memset(&stats, 0, sizeof(stats));
    int have_bench = 0;

    if (read_file(opt.weights_path, &weights, &weights_bytes) != 0) {
        exit_code = 1;
        goto cleanup;
    }
    SlmDenseConfig cfg;
    size_t data_offset = 0;
    if (slm_dense_parse_header(weights, weights_bytes, &cfg, &data_offset) != 0) {
        fprintf(stderr, "slm_cli: invalid SLM1 weights header: %s\n",
                opt.weights_path);
        exit_code = 1;
        goto cleanup;
    }

    int32_t eos_id = cfg.eos_id;
    if (opt.has_eos_id) {
        if (opt.eos_id < -1 || opt.eos_id >= (int)cfg.vocab_size) {
            fprintf(stderr, "slm_cli: --eos-id %d out of range [-1, %d]\n",
                    opt.eos_id, (int)cfg.vocab_size - 1);
            exit_code = 1;
            goto cleanup;
        }
        eos_id = (int32_t)opt.eos_id;
    }

    if (opt.tokenizer_path != NULL) {
        if (load_tokenizer(opt.tokenizer_path, &tok_blob, &tok_bytes, &tok_keys,
                           &tok_vals, &bpe_tbl) != 0) {
            exit_code = 1;
            goto cleanup;
        }
        have_tok = 1;
        if (bpe_tbl.vocab_size > cfg.vocab_size) {
            fprintf(stderr,
                    "slm_cli: tokenizer vocab_size (%d) exceeds model vocab_size (%d)\n",
                    (int)bpe_tbl.vocab_size, (int)cfg.vocab_size);
            exit_code = 1;
            goto cleanup;
        }
    }

    if (opt.has_prompt) {
        size_t text_chars = strlen(opt.prompt_text);
        if (text_chars == 0) {
            fprintf(stderr, "slm_cli: --prompt must be non-empty\n");
            exit_code = 1;
            goto cleanup;
        }
        if (text_chars > (size_t)0x7FFFFFF0u) {
            fprintf(stderr, "slm_cli: --prompt too long\n");
            exit_code = 1;
            goto cleanup;
        }
        int max_ids = (int)text_chars + 2;
        prompt_ids = (int32_t *)malloc((size_t)max_ids * sizeof(int32_t));
        int32_t *chunk_work =
            (int32_t *)malloc((size_t)text_chars * sizeof(int32_t));
        if (prompt_ids == NULL || chunk_work == NULL) {
            fprintf(stderr, "slm_cli: out of memory encoding prompt\n");
            free(chunk_work);
            exit_code = 1;
            goto cleanup;
        }
        int enc_len = 0;
        int erc = slm_bpe_encode(&bpe_tbl, (const uint8_t *)opt.prompt_text,
                                 text_chars, false, false, prompt_ids, max_ids,
                                 &enc_len, chunk_work, (int)text_chars);
        free(chunk_work);
        if (erc != SLM_BPE_OK) {
            fprintf(stderr, "slm_cli: tokenizer encode failed (rc=%d)\n", erc);
            exit_code = 1;
            goto cleanup;
        }
        if (enc_len < 1) {
            fprintf(stderr, "slm_cli: prompt encoded to zero tokens\n");
            exit_code = 1;
            goto cleanup;
        }
        prompt_len = enc_len;
    } else {
        if (!parse_prompt_ids(opt.prompt_ids_str, cfg.vocab_size, &prompt_ids,
                              &prompt_len)) {
            fprintf(stderr,
                    "slm_cli: invalid --prompt-ids (expected comma-separated IDs in [0, %d])\n",
                    (int)cfg.vocab_size - 1);
            exit_code = 1;
            goto cleanup;
        }
    }

    if (prompt_len > (int)cfg.context_length) {
        fprintf(stderr,
                "slm_cli: prompt length %d exceeds context_length %d\n",
                prompt_len, (int)cfg.context_length);
        exit_code = 1;
        goto cleanup;
    }
    if (opt.max_new_tokens > (int)cfg.context_length - prompt_len) {
        fprintf(stderr,
                "slm_cli: prompt_len %d + max_new_tokens %d exceeds context_length %d\n",
                prompt_len, opt.max_new_tokens, (int)cfg.context_length);
        exit_code = 1;
        goto cleanup;
    }

    size_t kv_n = slm_dense_kv_floats(&cfg);
    size_t sc_n = slm_dense_scratch_floats(&cfg);
    if (kv_n == 0 || sc_n == 0 || kv_n > SIZE_MAX / sizeof(float) ||
        sc_n > SIZE_MAX / sizeof(float)) {
        fprintf(stderr,
                "slm_cli: invalid model buffer sizes (kv=%zu, scratch=%zu)\n",
                kv_n, sc_n);
        exit_code = 1;
        goto cleanup;
    }
    kv_k = (float *)calloc(kv_n, sizeof(float));
    kv_v = (float *)calloc(kv_n, sizeof(float));
    scratch = (float *)calloc(sc_n, sizeof(float));
    logits = (float *)calloc((size_t)cfg.vocab_size, sizeof(float));
    work = (double *)calloc((size_t)cfg.vocab_size, sizeof(double));
    out_tokens = (int32_t *)calloc((size_t)cfg.context_length, sizeof(int32_t));
    if (kv_k == NULL || kv_v == NULL || scratch == NULL || logits == NULL ||
        work == NULL || out_tokens == NULL) {
        fprintf(stderr, "slm_cli: out of memory allocating inference buffers\n");
        exit_code = 1;
        goto cleanup;
    }

    uint64_t rng_state = opt.seed;
    int out_len = 0;
    int grc = slm_dense_generate_f32(
        weights, weights_bytes, prompt_ids, prompt_len, opt.max_new_tokens,
        (float)opt.temperature, eos_id, &rng_state, kv_k, kv_v, scratch, logits,
        work, out_tokens, &out_len);
    if (grc != 0) {
        fprintf(stderr, "slm_cli: generation failed (rc=%d)\n", grc);
        exit_code = 1;
        goto cleanup;
    }

    if (have_tok) {
        if (decode_ids(&bpe_tbl, out_tokens, out_len, &text_buf, &text_len) != 0) {
            fprintf(stderr,
                    "slm_cli: failed to decode output tokens with tokenizer\n");
            exit_code = 1;
            goto cleanup;
        }
    }

    if (opt.bench) {
        if (run_bench(weights, weights_bytes, &cfg, prompt_ids, prompt_len,
                      opt.max_new_tokens, kv_k, kv_v, scratch, logits, work,
                      &stats) != 0) {
            fprintf(stderr, "slm_cli: benchmark run failed\n");
            exit_code = 1;
            goto cleanup;
        }
        have_bench = 1;
    }

    if (opt.json) {
        printf("{\"prompt_ids\":");
        print_i32_array(prompt_ids, prompt_len);
        printf(",\"generated_ids\":");
        print_i32_array(out_tokens + prompt_len, out_len - prompt_len);
        printf(",\"all_ids\":");
        print_i32_array(out_tokens, out_len);
        if (have_tok && text_buf != NULL) {
            printf(",\"text\":");
            print_json_escaped(text_buf, text_len);
        }
        if (have_bench) {
            printf(",\"bench\":{\"dev_only\":true,\"warmup\":%d,\"runs\":%d,"
                   "\"ttft_ms_median\":%.4f,\"ttft_ms_p95\":%.4f,"
                   "\"decode_tok_s_median\":%.4f,\"decode_tok_s_p95\":%.4f,"
                   "\"weights_bytes\":%zu,\"kv_bytes\":%zu}",
                   stats.warmup, stats.runs, stats.ttft_ms_median,
                   stats.ttft_ms_p95, stats.decode_tok_s_median,
                   stats.decode_tok_s_p95, stats.weights_bytes, stats.kv_bytes);
        }
        printf("}\n");
    } else {
        printf("prompt_ids: ");
        print_i32_array(prompt_ids, prompt_len);
        printf("\ngenerated_ids: ");
        print_i32_array(out_tokens + prompt_len, out_len - prompt_len);
        printf("\nall_ids: ");
        print_i32_array(out_tokens, out_len);
        printf("\n");
        if (have_tok && text_buf != NULL) {
            fputs("text: ", stdout);
            fwrite(text_buf, 1, text_len, stdout);
            fputc('\n', stdout);
        }
        if (have_bench) {
            printf("dev-only bench: warmup=%d runs=%d max_new_tokens=%d\n",
                   stats.warmup, stats.runs, opt.max_new_tokens);
            printf("dev-only bench: ttft_ms median=%.4f p95=%.4f\n",
                   stats.ttft_ms_median, stats.ttft_ms_p95);
            printf("dev-only bench: decode_tok_s median=%.4f p95=%.4f\n",
                   stats.decode_tok_s_median, stats.decode_tok_s_p95);
            printf("dev-only bench: weights_bytes=%zu kv_bytes=%zu\n",
                   stats.weights_bytes, stats.kv_bytes);
        }
    }

cleanup:
    free(text_buf);
    free(out_tokens);
    free(work);
    free(logits);
    free(scratch);
    free(kv_v);
    free(kv_k);
    free(prompt_ids);
    free(tok_vals);
    free(tok_keys);
    free(tok_blob);
    free(weights);
    (void)tok_bytes;
    return exit_code;
}
