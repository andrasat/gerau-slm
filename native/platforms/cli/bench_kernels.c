/* bench_kernels.c — multi-thread C microbenchmark CLI for the SLM kernels.
 *
 * Platform CLI (may use OS APIs: pthreads, stdio, time).  Benchmarks the
 * Step 2 target shapes on a persistent pthread worker pool:
 *   d_model=256, ffn_hidden=1024, K=5 experts top_k=2 (expert_hidden=512),
 *   n_heads=8, head_dim=32, max_seq=256.
 *
 * Single-thread runs call the published core kernels directly; multi-thread
 * runs use the same core primitives (matvec/rms_norm/rope/quantize) split
 * across the persistent pool over disjoint output-row or head ranges.
 * A startup self-check verifies the multi-thread decomposition matches the
 * single-thread core kernels before any timing is reported.
 */
#define _POSIX_C_SOURCE 200809L

#include "slm_kernels.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D_MODEL 256
#define FFN_HIDDEN 1024
#define ROUTED_HIDDEN 512
#define N_EXPERTS 5
#define TOP_K 2
#define N_HEADS 8
#define HEAD_DIM 32
#define MAX_SEQ 256
#define RMS_EPS 1e-6f
#define ROPE_THETA 10000.0f

_Static_assert(D_MODEL == N_HEADS * HEAD_DIM, "d_model must equal n_heads * head_dim");

/* ------------------------------------------------------------------------- */
/* Deterministic data helpers                                                 */
/* ------------------------------------------------------------------------- */

static uint32_t g_rng = 0x9e3779b9u;

static uint32_t rng_next(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float rng_range(float lo, float hi) {
    float u = (float)(rng_next() >> 8) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static void fill_rand(float *dst, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = rng_range(lo, hi);
    }
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (p == NULL) {
        fprintf(stderr, "bench_kernels: out of memory\n");
        exit(1);
    }
    return p;
}

static inline float bench_gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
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

static void partition_range(int total, int tid, int nthreads, int *start, int *end) {
    int base = total / nthreads;
    int rem = total % nthreads;
    int len = base + (tid < rem ? 1 : 0);
    *start = tid * base + (tid < rem ? tid : rem);
    *end = *start + len;
}

/* ------------------------------------------------------------------------- */
/* Persistent pthread worker pool                                             */
/* ------------------------------------------------------------------------- */

typedef void (*pool_task_fn)(void *ctx, int tid, int nthreads);

typedef struct pool {
    pthread_mutex_t mu;
    pthread_cond_t cond_work;
    pthread_cond_t cond_done;
    pthread_t *threads;
    void *worker_args;
    int n_threads;
    int n_workers;
    unsigned long long generation;
    int quit;
    pool_task_fn task;
    void *ctx;
    int done;
} pool_t;

typedef struct {
    pool_t *pool;
    int tid;
} worker_arg_t;

static void *pool_worker_main(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    pool_t *p = wa->pool;
    int tid = wa->tid;
    unsigned long long seen = 0;

    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->quit && p->generation == seen) {
            pthread_cond_wait(&p->cond_work, &p->mu);
        }
        if (p->quit) {
            break;
        }
        seen = p->generation;
        pool_task_fn fn = p->task;
        void *ctx = p->ctx;
        int nth = p->n_threads;
        pthread_mutex_unlock(&p->mu);
        fn(ctx, tid, nth);
        pthread_mutex_lock(&p->mu);
        p->done++;
        if (p->done == p->n_workers) {
            pthread_cond_signal(&p->cond_done);
        }
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static int pool_init(pool_t *p, int n_threads) {
    memset(p, 0, sizeof(*p));
    p->n_threads = n_threads;
    p->n_workers = n_threads - 1;
    if (pthread_mutex_init(&p->mu, NULL) != 0) {
        return -1;
    }
    if (pthread_cond_init(&p->cond_work, NULL) != 0) {
        pthread_mutex_destroy(&p->mu);
        return -1;
    }
    if (pthread_cond_init(&p->cond_done, NULL) != 0) {
        pthread_cond_destroy(&p->cond_work);
        pthread_mutex_destroy(&p->mu);
        return -1;
    }
    if (p->n_workers <= 0) {
        return 0;
    }
    p->threads = (pthread_t *)xcalloc((size_t)p->n_workers, sizeof(pthread_t));
    p->worker_args = xcalloc((size_t)p->n_workers, sizeof(worker_arg_t));
    worker_arg_t *args = (worker_arg_t *)p->worker_args;
    int created = 0;
    for (int i = 0; i < p->n_workers; ++i) {
        args[i].pool = p;
        args[i].tid = i + 1;
        if (pthread_create(&p->threads[i], NULL, pool_worker_main, &args[i]) != 0) {
            fprintf(stderr, "bench_kernels: pthread_create failed\n");
            pthread_mutex_lock(&p->mu);
            p->quit = 1;
            pthread_cond_broadcast(&p->cond_work);
            pthread_mutex_unlock(&p->mu);
            for (int j = 0; j < created; ++j) {
                pthread_join(p->threads[j], NULL);
            }
            free(p->threads);
            free(p->worker_args);
            p->threads = NULL;
            p->worker_args = NULL;
            pthread_cond_destroy(&p->cond_done);
            pthread_cond_destroy(&p->cond_work);
            pthread_mutex_destroy(&p->mu);
            return -1;
        }
        created++;
    }
    return 0;
}

static void pool_run(pool_t *p, pool_task_fn fn, void *ctx) {
    if (p->n_threads <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->task = fn;
    p->ctx = ctx;
    p->done = 0;
    p->generation++;
    pthread_cond_broadcast(&p->cond_work);
    pthread_mutex_unlock(&p->mu);

    fn(ctx, 0, p->n_threads);

    pthread_mutex_lock(&p->mu);
    while (p->done < p->n_workers) {
        pthread_cond_wait(&p->cond_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

static void pool_destroy(pool_t *p) {
    if (p->n_threads > 1) {
        pthread_mutex_lock(&p->mu);
        p->quit = 1;
        pthread_cond_broadcast(&p->cond_work);
        pthread_mutex_unlock(&p->mu);
        for (int i = 0; i < p->n_workers; ++i) {
            pthread_join(p->threads[i], NULL);
        }
        free(p->threads);
        free(p->worker_args);
        p->threads = NULL;
        p->worker_args = NULL;
    }
    pthread_cond_destroy(&p->cond_done);
    pthread_cond_destroy(&p->cond_work);
    pthread_mutex_destroy(&p->mu);
}

/* ------------------------------------------------------------------------- */
/* Router selection (same semantics as core slm_router_select)                */
/* ------------------------------------------------------------------------- */

static void bench_router_select(const float *x, const float *w_router,
                                int d_model, int n_experts, int top_k,
                                float *probs, int32_t *out_indices,
                                float *out_gates) {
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

/* ------------------------------------------------------------------------- */
/* Dense FFN f32                                                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    float *x, *out, *scratch, *w_up, *w_down;
} dense_f32_state_t;

static void dense_f32_core(dense_f32_state_t *s) {
    slm_dense_ffn_f32(s->out, s->x, s->w_up, s->w_down, s->scratch,
                      D_MODEL, FFN_HIDDEN);
}

static void dense_f32_up_task(void *vctx, int tid, int nthreads) {
    dense_f32_state_t *s = (dense_f32_state_t *)vctx;
    int r0, r1;
    partition_range(FFN_HIDDEN, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_f32(s->scratch + r0, s->w_up + (size_t)r0 * D_MODEL, s->x,
                   rows, D_MODEL);
    for (int i = r0; i < r1; ++i) {
        s->scratch[i] = bench_gelu(s->scratch[i]);
    }
}

static void dense_f32_down_task(void *vctx, int tid, int nthreads) {
    dense_f32_state_t *s = (dense_f32_state_t *)vctx;
    int r0, r1;
    partition_range(D_MODEL, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_f32(s->out + r0, s->w_down + (size_t)r0 * FFN_HIDDEN,
                   s->scratch, rows, FFN_HIDDEN);
}

static void dense_f32_phases(dense_f32_state_t *s, pool_t *pool) {
    pool_run(pool, dense_f32_up_task, s);
    pool_run(pool, dense_f32_down_task, s);
}

static void dense_f32_run(void *vctx, pool_t *pool) {
    dense_f32_state_t *s = (dense_f32_state_t *)vctx;
    if (pool->n_threads <= 1) {
        dense_f32_core(s);
    } else {
        dense_f32_phases(s, pool);
    }
}

static void dense_f32_init(dense_f32_state_t *s) {
    s->x = (float *)xcalloc(D_MODEL, sizeof(float));
    s->out = (float *)xcalloc(D_MODEL, sizeof(float));
    s->scratch = (float *)xcalloc(FFN_HIDDEN, sizeof(float));
    s->w_up = (float *)xcalloc((size_t)FFN_HIDDEN * D_MODEL, sizeof(float));
    s->w_down = (float *)xcalloc((size_t)D_MODEL * FFN_HIDDEN, sizeof(float));
    fill_rand(s->x, D_MODEL, -1.0f, 1.0f);
    fill_rand(s->w_up, (size_t)FFN_HIDDEN * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->w_down, (size_t)D_MODEL * FFN_HIDDEN, -0.05f, 0.05f);
}

static void dense_f32_destroy(void *vctx) {
    dense_f32_state_t *s = (dense_f32_state_t *)vctx;
    free(s->x);
    free(s->out);
    free(s->scratch);
    free(s->w_up);
    free(s->w_down);
    free(s);
}

static void dense_f32_verify(void *vctx, pool_t *pool) {
    dense_f32_state_t *s = (dense_f32_state_t *)vctx;
    float saved[D_MODEL];
    dense_f32_core(s);
    memcpy(saved, s->out, sizeof(saved));
    dense_f32_phases(s, pool);
    double diff = max_abs_diff_f32(saved, s->out, D_MODEL);
    if (diff > 1e-4) {
        fprintf(stderr, "bench self-check failed: dense_ffn_f32 diff=%g\n", diff);
        exit(1);
    }
}

/* ------------------------------------------------------------------------- */
/* Dense FFN i8                                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    float *x, *out, *scratch_f32, *w_up_scale, *w_down_scale;
    int8_t *scratch_i8, *w_up_q, *w_down_q;
    float x_scale, h_scale;
} dense_i8_state_t;

static void dense_i8_core(dense_i8_state_t *s) {
    slm_dense_ffn_i8(s->out, s->x, s->w_up_q, s->w_up_scale,
                     s->w_down_q, s->w_down_scale,
                     s->scratch_f32, s->scratch_i8, D_MODEL, FFN_HIDDEN);
}

static void dense_i8_up_task(void *vctx, int tid, int nthreads) {
    dense_i8_state_t *s = (dense_i8_state_t *)vctx;
    int r0, r1;
    partition_range(FFN_HIDDEN, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_i8(s->scratch_f32 + r0,
                  s->w_up_q + (size_t)r0 * D_MODEL,
                  s->w_up_scale + r0,
                  s->scratch_i8, s->x_scale, rows, D_MODEL);
    for (int i = r0; i < r1; ++i) {
        s->scratch_f32[i] = bench_gelu(s->scratch_f32[i]);
    }
}

static void dense_i8_down_task(void *vctx, int tid, int nthreads) {
    dense_i8_state_t *s = (dense_i8_state_t *)vctx;
    int r0, r1;
    partition_range(D_MODEL, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_i8(s->out + r0,
                  s->w_down_q + (size_t)r0 * FFN_HIDDEN,
                  s->w_down_scale + r0,
                  s->scratch_i8, s->h_scale, rows, FFN_HIDDEN);
}

static void dense_i8_phases(dense_i8_state_t *s, pool_t *pool) {
    slm_quantize_row_i8(s->scratch_i8, &s->x_scale, s->x, D_MODEL);
    pool_run(pool, dense_i8_up_task, s);
    slm_quantize_row_i8(s->scratch_i8, &s->h_scale, s->scratch_f32, FFN_HIDDEN);
    pool_run(pool, dense_i8_down_task, s);
}

static void dense_i8_run(void *vctx, pool_t *pool) {
    dense_i8_state_t *s = (dense_i8_state_t *)vctx;
    if (pool->n_threads <= 1) {
        dense_i8_core(s);
    } else {
        dense_i8_phases(s, pool);
    }
}

static void dense_i8_init(dense_i8_state_t *s) {
    s->x = (float *)xcalloc(D_MODEL, sizeof(float));
    s->out = (float *)xcalloc(D_MODEL, sizeof(float));
    s->scratch_f32 = (float *)xcalloc(FFN_HIDDEN, sizeof(float));
    s->scratch_i8 = (int8_t *)xcalloc(FFN_HIDDEN, sizeof(int8_t));
    s->w_up_q = (int8_t *)xcalloc((size_t)FFN_HIDDEN * D_MODEL, sizeof(int8_t));
    s->w_down_q = (int8_t *)xcalloc((size_t)D_MODEL * FFN_HIDDEN, sizeof(int8_t));
    s->w_up_scale = (float *)xcalloc(FFN_HIDDEN, sizeof(float));
    s->w_down_scale = (float *)xcalloc(D_MODEL, sizeof(float));

    fill_rand(s->x, D_MODEL, -1.0f, 1.0f);

    float *tmp = (float *)xcalloc((size_t)FFN_HIDDEN * D_MODEL, sizeof(float));
    fill_rand(tmp, (size_t)FFN_HIDDEN * D_MODEL, -0.05f, 0.05f);
    for (int r = 0; r < FFN_HIDDEN; ++r) {
        slm_quantize_row_i8(s->w_up_q + (size_t)r * D_MODEL, &s->w_up_scale[r],
                            tmp + (size_t)r * D_MODEL, D_MODEL);
    }
    fill_rand(tmp, (size_t)D_MODEL * FFN_HIDDEN, -0.05f, 0.05f);
    for (int r = 0; r < D_MODEL; ++r) {
        slm_quantize_row_i8(s->w_down_q + (size_t)r * FFN_HIDDEN,
                            &s->w_down_scale[r],
                            tmp + (size_t)r * FFN_HIDDEN, FFN_HIDDEN);
    }
    free(tmp);
}

static void dense_i8_destroy(void *vctx) {
    dense_i8_state_t *s = (dense_i8_state_t *)vctx;
    free(s->x);
    free(s->out);
    free(s->scratch_f32);
    free(s->scratch_i8);
    free(s->w_up_q);
    free(s->w_down_q);
    free(s->w_up_scale);
    free(s->w_down_scale);
    free(s);
}

static void dense_i8_verify(void *vctx, pool_t *pool) {
    dense_i8_state_t *s = (dense_i8_state_t *)vctx;
    float saved[D_MODEL];
    dense_i8_core(s);
    memcpy(saved, s->out, sizeof(saved));
    dense_i8_phases(s, pool);
    double diff = max_abs_diff_f32(saved, s->out, D_MODEL);
    if (diff > 1e-4) {
        fprintf(stderr, "bench self-check failed: dense_ffn_i8 diff=%g\n", diff);
        exit(1);
    }
}

/* ------------------------------------------------------------------------- */
/* Routed FFN f32                                                             */
/* ------------------------------------------------------------------------- */

typedef struct {
    float *x, *out, *router, *w_up, *w_down, *scratch;
    int32_t idx[TOP_K];
    float gates[TOP_K];
    int cur_slot, cur_expert;
    float cur_gate;
} routed_f32_state_t;

static void routed_f32_core(routed_f32_state_t *s) {
    slm_routed_ffn_f32(s->out, s->x, s->router, s->w_up, s->w_down, s->scratch,
                       D_MODEL, ROUTED_HIDDEN, N_EXPERTS, TOP_K, s->idx, s->gates);
}

static void routed_f32_up_task(void *vctx, int tid, int nthreads) {
    routed_f32_state_t *s = (routed_f32_state_t *)vctx;
    int r0, r1;
    partition_range(ROUTED_HIDDEN, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    float *hidden = s->scratch + N_EXPERTS;
    const float *wup_e = s->w_up + (size_t)s->cur_expert * ROUTED_HIDDEN * D_MODEL;
    slm_matvec_f32(hidden + r0, wup_e + (size_t)r0 * D_MODEL, s->x, rows, D_MODEL);
    for (int i = r0; i < r1; ++i) {
        hidden[i] = bench_gelu(hidden[i]);
    }
}

static void routed_f32_down_task(void *vctx, int tid, int nthreads) {
    routed_f32_state_t *s = (routed_f32_state_t *)vctx;
    int r0, r1;
    partition_range(D_MODEL, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    float *hidden = s->scratch + N_EXPERTS;
    float *expert_out = hidden + ROUTED_HIDDEN;
    const float *wdn_e = s->w_down + (size_t)s->cur_expert * D_MODEL * ROUTED_HIDDEN;
    slm_matvec_f32(expert_out + r0, wdn_e + (size_t)r0 * ROUTED_HIDDEN,
                   hidden, rows, ROUTED_HIDDEN);
    float g = s->cur_gate;
    for (int i = r0; i < r1; ++i) {
        float v = g * expert_out[i];
        if (s->cur_slot == 0) {
            s->out[i] = v;
        } else {
            s->out[i] += v;
        }
    }
}

static void routed_f32_phases(routed_f32_state_t *s, pool_t *pool) {
    bench_router_select(s->x, s->router, D_MODEL, N_EXPERTS, TOP_K,
                        s->scratch, s->idx, s->gates);
    for (int j = 0; j < TOP_K; ++j) {
        s->cur_slot = j;
        s->cur_expert = (int)s->idx[j];
        s->cur_gate = s->gates[j];
        pool_run(pool, routed_f32_up_task, s);
        pool_run(pool, routed_f32_down_task, s);
    }
}

static void routed_f32_run(void *vctx, pool_t *pool) {
    routed_f32_state_t *s = (routed_f32_state_t *)vctx;
    if (pool->n_threads <= 1) {
        routed_f32_core(s);
    } else {
        routed_f32_phases(s, pool);
    }
}

static void routed_f32_init(routed_f32_state_t *s) {
    s->x = (float *)xcalloc(D_MODEL, sizeof(float));
    s->out = (float *)xcalloc(D_MODEL, sizeof(float));
    s->router = (float *)xcalloc((size_t)N_EXPERTS * D_MODEL, sizeof(float));
    s->w_up = (float *)xcalloc((size_t)N_EXPERTS * ROUTED_HIDDEN * D_MODEL, sizeof(float));
    s->w_down = (float *)xcalloc((size_t)N_EXPERTS * D_MODEL * ROUTED_HIDDEN, sizeof(float));
    s->scratch = (float *)xcalloc(N_EXPERTS + ROUTED_HIDDEN + D_MODEL, sizeof(float));
    fill_rand(s->x, D_MODEL, -1.0f, 1.0f);
    fill_rand(s->router, (size_t)N_EXPERTS * D_MODEL, -0.3f, 0.3f);
    fill_rand(s->w_up, (size_t)N_EXPERTS * ROUTED_HIDDEN * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->w_down, (size_t)N_EXPERTS * D_MODEL * ROUTED_HIDDEN, -0.05f, 0.05f);
    s->cur_slot = 0;
    s->cur_expert = 0;
    s->cur_gate = 0.0f;
}

static void routed_f32_destroy(void *vctx) {
    routed_f32_state_t *s = (routed_f32_state_t *)vctx;
    free(s->x);
    free(s->out);
    free(s->router);
    free(s->w_up);
    free(s->w_down);
    free(s->scratch);
    free(s);
}

static void routed_f32_verify(void *vctx, pool_t *pool) {
    routed_f32_state_t *s = (routed_f32_state_t *)vctx;
    float saved[D_MODEL];
    int32_t saved_idx[TOP_K];
    float saved_gates[TOP_K];
    routed_f32_core(s);
    memcpy(saved, s->out, sizeof(saved));
    memcpy(saved_idx, s->idx, sizeof(saved_idx));
    memcpy(saved_gates, s->gates, sizeof(saved_gates));

    routed_f32_phases(s, pool);

    int bad_idx = 0;
    for (int j = 0; j < TOP_K; ++j) {
        if (s->idx[j] != saved_idx[j]) {
            bad_idx = 1;
        }
    }
    double diff = max_abs_diff_f32(saved, s->out, D_MODEL);
    double gdiff = max_abs_diff_f32(saved_gates, s->gates, TOP_K);
    if (bad_idx || gdiff > 1e-5 || diff > 1e-4) {
        fprintf(stderr,
                "bench self-check failed: routed_ffn_f32 idx_bad=%d gate_diff=%g out_diff=%g\n",
                bad_idx, gdiff, diff);
        exit(1);
    }
}

/* ------------------------------------------------------------------------- */
/* Routed FFN i8                                                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    float *x, *out, *router, *scratch_f32, *w_up_scale, *w_down_scale;
    int8_t *scratch_i8, *w_up_q, *w_down_q;
    int32_t idx[TOP_K];
    float gates[TOP_K];
    int cur_slot, cur_expert;
    float cur_gate, x_scale, h_scale;
} routed_i8_state_t;

static void routed_i8_core(routed_i8_state_t *s) {
    slm_routed_ffn_i8(s->out, s->x, s->router,
                      s->w_up_q, s->w_up_scale, s->w_down_q, s->w_down_scale,
                      s->scratch_f32, s->scratch_i8,
                      D_MODEL, ROUTED_HIDDEN, N_EXPERTS, TOP_K,
                      s->idx, s->gates);
}

static void routed_i8_up_task(void *vctx, int tid, int nthreads) {
    routed_i8_state_t *s = (routed_i8_state_t *)vctx;
    int r0, r1;
    partition_range(ROUTED_HIDDEN, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    float *hidden = s->scratch_f32 + N_EXPERTS;
    const int8_t *wup_e = s->w_up_q + (size_t)s->cur_expert * ROUTED_HIDDEN * D_MODEL;
    const float *wup_s = s->w_up_scale + (size_t)s->cur_expert * ROUTED_HIDDEN;
    slm_matvec_i8(hidden + r0, wup_e + (size_t)r0 * D_MODEL, wup_s + r0,
                  s->scratch_i8, s->x_scale, rows, D_MODEL);
    for (int i = r0; i < r1; ++i) {
        hidden[i] = bench_gelu(hidden[i]);
    }
}

static void routed_i8_down_task(void *vctx, int tid, int nthreads) {
    routed_i8_state_t *s = (routed_i8_state_t *)vctx;
    int r0, r1;
    partition_range(D_MODEL, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    float *hidden = s->scratch_f32 + N_EXPERTS;
    float *expert_out = hidden + ROUTED_HIDDEN;
    const int8_t *wdn_e = s->w_down_q + (size_t)s->cur_expert * D_MODEL * ROUTED_HIDDEN;
    const float *wdn_s = s->w_down_scale + (size_t)s->cur_expert * D_MODEL;
    slm_matvec_i8(expert_out + r0, wdn_e + (size_t)r0 * ROUTED_HIDDEN, wdn_s + r0,
                  s->scratch_i8, s->h_scale, rows, ROUTED_HIDDEN);
    float g = s->cur_gate;
    for (int i = r0; i < r1; ++i) {
        float v = g * expert_out[i];
        if (s->cur_slot == 0) {
            s->out[i] = v;
        } else {
            s->out[i] += v;
        }
    }
}

static void routed_i8_phases(routed_i8_state_t *s, pool_t *pool) {
    bench_router_select(s->x, s->router, D_MODEL, N_EXPERTS, TOP_K,
                        s->scratch_f32, s->idx, s->gates);
    for (int j = 0; j < TOP_K; ++j) {
        s->cur_slot = j;
        s->cur_expert = (int)s->idx[j];
        s->cur_gate = s->gates[j];
        slm_quantize_row_i8(s->scratch_i8, &s->x_scale, s->x, D_MODEL);
        pool_run(pool, routed_i8_up_task, s);
        slm_quantize_row_i8(s->scratch_i8, &s->h_scale,
                            s->scratch_f32 + N_EXPERTS, ROUTED_HIDDEN);
        pool_run(pool, routed_i8_down_task, s);
    }
}

static void routed_i8_run(void *vctx, pool_t *pool) {
    routed_i8_state_t *s = (routed_i8_state_t *)vctx;
    if (pool->n_threads <= 1) {
        routed_i8_core(s);
    } else {
        routed_i8_phases(s, pool);
    }
}

static void routed_i8_init(routed_i8_state_t *s) {
    s->x = (float *)xcalloc(D_MODEL, sizeof(float));
    s->out = (float *)xcalloc(D_MODEL, sizeof(float));
    s->router = (float *)xcalloc((size_t)N_EXPERTS * D_MODEL, sizeof(float));
    s->scratch_f32 = (float *)xcalloc(N_EXPERTS + ROUTED_HIDDEN + D_MODEL, sizeof(float));
    s->scratch_i8 = (int8_t *)xcalloc(ROUTED_HIDDEN, sizeof(int8_t));
    s->w_up_q = (int8_t *)xcalloc((size_t)N_EXPERTS * ROUTED_HIDDEN * D_MODEL, sizeof(int8_t));
    s->w_down_q = (int8_t *)xcalloc((size_t)N_EXPERTS * D_MODEL * ROUTED_HIDDEN, sizeof(int8_t));
    s->w_up_scale = (float *)xcalloc((size_t)N_EXPERTS * ROUTED_HIDDEN, sizeof(float));
    s->w_down_scale = (float *)xcalloc((size_t)N_EXPERTS * D_MODEL, sizeof(float));

    fill_rand(s->x, D_MODEL, -1.0f, 1.0f);
    fill_rand(s->router, (size_t)N_EXPERTS * D_MODEL, -0.3f, 0.3f);

    float *tmp = (float *)xcalloc((size_t)N_EXPERTS * ROUTED_HIDDEN * D_MODEL,
                                  sizeof(float));
    fill_rand(tmp, (size_t)N_EXPERTS * ROUTED_HIDDEN * D_MODEL, -0.05f, 0.05f);
    for (int e = 0; e < N_EXPERTS; ++e) {
        for (int r = 0; r < ROUTED_HIDDEN; ++r) {
            size_t idx = ((size_t)e * ROUTED_HIDDEN + (size_t)r) * D_MODEL;
            slm_quantize_row_i8(s->w_up_q + idx,
                                &s->w_up_scale[(size_t)e * ROUTED_HIDDEN + (size_t)r],
                                tmp + idx, D_MODEL);
        }
    }
    fill_rand(tmp, (size_t)N_EXPERTS * D_MODEL * ROUTED_HIDDEN, -0.05f, 0.05f);
    for (int e = 0; e < N_EXPERTS; ++e) {
        for (int r = 0; r < D_MODEL; ++r) {
            size_t idx = ((size_t)e * D_MODEL + (size_t)r) * ROUTED_HIDDEN;
            slm_quantize_row_i8(s->w_down_q + idx,
                                &s->w_down_scale[(size_t)e * D_MODEL + (size_t)r],
                                tmp + idx, ROUTED_HIDDEN);
        }
    }
    free(tmp);

    s->cur_slot = 0;
    s->cur_expert = 0;
    s->cur_gate = 0.0f;
    s->x_scale = 1.0f;
    s->h_scale = 1.0f;
}

static void routed_i8_destroy(void *vctx) {
    routed_i8_state_t *s = (routed_i8_state_t *)vctx;
    free(s->x);
    free(s->out);
    free(s->router);
    free(s->scratch_f32);
    free(s->scratch_i8);
    free(s->w_up_q);
    free(s->w_down_q);
    free(s->w_up_scale);
    free(s->w_down_scale);
    free(s);
}

static void routed_i8_verify(void *vctx, pool_t *pool) {
    routed_i8_state_t *s = (routed_i8_state_t *)vctx;
    float saved[D_MODEL];
    int32_t saved_idx[TOP_K];
    float saved_gates[TOP_K];
    routed_i8_core(s);
    memcpy(saved, s->out, sizeof(saved));
    memcpy(saved_idx, s->idx, sizeof(saved_idx));
    memcpy(saved_gates, s->gates, sizeof(saved_gates));

    routed_i8_phases(s, pool);

    int bad_idx = 0;
    for (int j = 0; j < TOP_K; ++j) {
        if (s->idx[j] != saved_idx[j]) {
            bad_idx = 1;
        }
    }
    double diff = max_abs_diff_f32(saved, s->out, D_MODEL);
    double gdiff = max_abs_diff_f32(saved_gates, s->gates, TOP_K);
    if (bad_idx || gdiff > 1e-5 || diff > 1e-4) {
        fprintf(stderr,
                "bench self-check failed: routed_ffn_i8 idx_bad=%d gate_diff=%g out_diff=%g\n",
                bad_idx, gdiff, diff);
        exit(1);
    }
}

/* ------------------------------------------------------------------------- */
/* Decode step dense f32                                                      */
/* ------------------------------------------------------------------------- */

typedef struct {
    float *x_init, *x;
    float *kv_k, *kv_v;
    float *norm1, *norm2;
    float *wq, *wk, *wv, *wo;
    float *w_up, *w_down;
    float *scratch; /* core contract: 4*d + max_seq + ffn_hidden */
    /* parallel-path private buffers */
    float *xn, *q, *k, *v, *attn_out, *proj, *scores, *hidden;
    int pos;
} decode_f32_state_t;

static void decode_f32_reset_x(decode_f32_state_t *s) {
    memcpy(s->x, s->x_init, (size_t)D_MODEL * sizeof(float));
}

static void decode_f32_core(decode_f32_state_t *s) {
    decode_f32_reset_x(s);
    slm_decode_step_dense_f32(s->x, s->kv_k, s->kv_v,
                              s->norm1, s->wq, s->wk, s->wv, s->wo,
                              s->norm2, s->w_up, s->w_down, s->scratch,
                              D_MODEL, N_HEADS, HEAD_DIM, FFN_HIDDEN,
                              MAX_SEQ, s->pos, RMS_EPS, ROPE_THETA);
}

static void decode_qkv_task(void *vctx, int tid, int nthreads) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    int h0, h1;
    partition_range(N_HEADS, tid, nthreads, &h0, &h1);
    int nh = h1 - h0;
    if (nh <= 0) {
        return;
    }
    int row0 = h0 * HEAD_DIM;
    int rows = nh * HEAD_DIM;
    slm_matvec_f32(s->q + row0, s->wq + (size_t)row0 * D_MODEL, s->xn, rows, D_MODEL);
    slm_matvec_f32(s->k + row0, s->wk + (size_t)row0 * D_MODEL, s->xn, rows, D_MODEL);
    slm_matvec_f32(s->v + row0, s->wv + (size_t)row0 * D_MODEL, s->xn, rows, D_MODEL);
    slm_rope_apply_f32(s->q + row0, nh, HEAD_DIM, s->pos, ROPE_THETA);
    slm_rope_apply_f32(s->k + row0, nh, HEAD_DIM, s->pos, ROPE_THETA);
    for (int h = h0; h < h1; ++h) {
        size_t base = ((size_t)h * MAX_SEQ + (size_t)s->pos) * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; ++d) {
            s->kv_k[base + (size_t)d] = s->k[h * HEAD_DIM + d];
            s->kv_v[base + (size_t)d] = s->v[h * HEAD_DIM + d];
        }
    }
}

static void decode_attn_task(void *vctx, int tid, int nthreads) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    int h0, h1;
    partition_range(N_HEADS, tid, nthreads, &h0, &h1);
    int pos = s->pos;
    for (int h = h0; h < h1; ++h) {
        const float *q_h = s->q + (size_t)h * HEAD_DIM;
        float *sc = s->scores + (size_t)h * MAX_SEQ;
        float max_s = -INFINITY;
        for (int t = 0; t <= pos; ++t) {
            const float *k_t = s->kv_k + ((size_t)h * MAX_SEQ + (size_t)t) * HEAD_DIM;
            float dot = 0.0f;
            for (int d = 0; d < HEAD_DIM; ++d) {
                dot += q_h[d] * k_t[d];
            }
            float v = dot / sqrtf((float)HEAD_DIM);
            sc[t] = v;
            if (v > max_s) {
                max_s = v;
            }
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            float e = expf(sc[t] - max_s);
            sc[t] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        float *attn_h = s->attn_out + (size_t)h * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; ++d) {
            attn_h[d] = 0.0f;
        }
        for (int t = 0; t <= pos; ++t) {
            float p = sc[t] * inv;
            const float *v_t = s->kv_v + ((size_t)h * MAX_SEQ + (size_t)t) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) {
                attn_h[d] += p * v_t[d];
            }
        }
    }
}

static void decode_wo_task(void *vctx, int tid, int nthreads) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    int r0, r1;
    partition_range(D_MODEL, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_f32(s->proj + r0, s->wo + (size_t)r0 * D_MODEL,
                   s->attn_out, rows, D_MODEL);
    for (int i = r0; i < r1; ++i) {
        s->x[i] += s->proj[i];
    }
}

static void decode_ffn_up_task(void *vctx, int tid, int nthreads) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    int r0, r1;
    partition_range(FFN_HIDDEN, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_f32(s->hidden + r0, s->w_up + (size_t)r0 * D_MODEL,
                   s->xn, rows, D_MODEL);
    for (int i = r0; i < r1; ++i) {
        s->hidden[i] = bench_gelu(s->hidden[i]);
    }
}

static void decode_ffn_down_task(void *vctx, int tid, int nthreads) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    int r0, r1;
    partition_range(D_MODEL, tid, nthreads, &r0, &r1);
    int rows = r1 - r0;
    if (rows <= 0) {
        return;
    }
    slm_matvec_f32(s->proj + r0, s->w_down + (size_t)r0 * FFN_HIDDEN,
                   s->hidden, rows, FFN_HIDDEN);
    for (int i = r0; i < r1; ++i) {
        s->x[i] += s->proj[i];
    }
}

static void decode_f32_phases(decode_f32_state_t *s, pool_t *pool) {
    decode_f32_reset_x(s);
    slm_rms_norm_f32(s->xn, s->x, s->norm1, D_MODEL, RMS_EPS);
    pool_run(pool, decode_qkv_task, s);
    pool_run(pool, decode_attn_task, s);
    pool_run(pool, decode_wo_task, s);
    slm_rms_norm_f32(s->xn, s->x, s->norm2, D_MODEL, RMS_EPS);
    pool_run(pool, decode_ffn_up_task, s);
    pool_run(pool, decode_ffn_down_task, s);
}

static void decode_f32_run(void *vctx, pool_t *pool) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    if (pool->n_threads <= 1) {
        decode_f32_core(s);
    } else {
        decode_f32_phases(s, pool);
    }
}

static void decode_f32_init(decode_f32_state_t *s, int pos) {
    size_t kv_n = (size_t)N_HEADS * MAX_SEQ * HEAD_DIM;
    s->x_init = (float *)xcalloc(D_MODEL, sizeof(float));
    s->x = (float *)xcalloc(D_MODEL, sizeof(float));
    s->kv_k = (float *)xcalloc(kv_n, sizeof(float));
    s->kv_v = (float *)xcalloc(kv_n, sizeof(float));
    s->norm1 = (float *)xcalloc(D_MODEL, sizeof(float));
    s->norm2 = (float *)xcalloc(D_MODEL, sizeof(float));
    s->wq = (float *)xcalloc((size_t)D_MODEL * D_MODEL, sizeof(float));
    s->wk = (float *)xcalloc((size_t)D_MODEL * D_MODEL, sizeof(float));
    s->wv = (float *)xcalloc((size_t)D_MODEL * D_MODEL, sizeof(float));
    s->wo = (float *)xcalloc((size_t)D_MODEL * D_MODEL, sizeof(float));
    s->w_up = (float *)xcalloc((size_t)FFN_HIDDEN * D_MODEL, sizeof(float));
    s->w_down = (float *)xcalloc((size_t)D_MODEL * FFN_HIDDEN, sizeof(float));
    s->scratch = (float *)xcalloc(4 * D_MODEL + MAX_SEQ + FFN_HIDDEN, sizeof(float));
    s->xn = (float *)xcalloc(D_MODEL, sizeof(float));
    s->q = (float *)xcalloc(D_MODEL, sizeof(float));
    s->k = (float *)xcalloc(D_MODEL, sizeof(float));
    s->v = (float *)xcalloc(D_MODEL, sizeof(float));
    s->attn_out = (float *)xcalloc(D_MODEL, sizeof(float));
    s->proj = (float *)xcalloc(D_MODEL, sizeof(float));
    s->scores = (float *)xcalloc((size_t)N_HEADS * MAX_SEQ, sizeof(float));
    s->hidden = (float *)xcalloc(FFN_HIDDEN, sizeof(float));
    s->pos = pos;

    fill_rand(s->x_init, D_MODEL, -1.0f, 1.0f);
    fill_rand(s->norm1, D_MODEL, 0.8f, 1.2f);
    fill_rand(s->norm2, D_MODEL, 0.8f, 1.2f);
    fill_rand(s->wq, (size_t)D_MODEL * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->wk, (size_t)D_MODEL * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->wv, (size_t)D_MODEL * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->wo, (size_t)D_MODEL * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->w_up, (size_t)FFN_HIDDEN * D_MODEL, -0.05f, 0.05f);
    fill_rand(s->w_down, (size_t)D_MODEL * FFN_HIDDEN, -0.05f, 0.05f);
    fill_rand(s->kv_k, kv_n, -0.5f, 0.5f);
    fill_rand(s->kv_v, kv_n, -0.5f, 0.5f);
}

static void decode_f32_destroy(void *vctx) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    free(s->x_init);
    free(s->x);
    free(s->kv_k);
    free(s->kv_v);
    free(s->norm1);
    free(s->norm2);
    free(s->wq);
    free(s->wk);
    free(s->wv);
    free(s->wo);
    free(s->w_up);
    free(s->w_down);
    free(s->scratch);
    free(s->xn);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->attn_out);
    free(s->proj);
    free(s->scores);
    free(s->hidden);
    free(s);
}

static void decode_f32_verify(void *vctx, pool_t *pool) {
    decode_f32_state_t *s = (decode_f32_state_t *)vctx;
    float saved[D_MODEL];
    decode_f32_core(s);
    memcpy(saved, s->x, sizeof(saved));
    decode_f32_phases(s, pool);
    double diff = max_abs_diff_f32(saved, s->x, D_MODEL);
    if (diff > 1e-4) {
        fprintf(stderr, "bench self-check failed: decode_step_dense_f32 pos=%d diff=%g\n",
                s->pos, diff);
        exit(1);
    }
}

/* ------------------------------------------------------------------------- */
/* Benchmark case registry, timing, output                                    */
/* ------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    void *state;
    void (*run)(void *state, pool_t *pool);
    void (*destroy)(void *state);
    void (*verify)(void *state, pool_t *pool);
    double macs_per_op;
    int pos; /* -1 for non-decode cases */
} bench_case_t;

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

/* Linear-interpolation percentile matching numpy.percentile(method="linear"). */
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

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void bench_measure(bench_case_t *c, pool_t *pool, int warmup, int runs,
                          double *median_us, double *p95_us) {
    for (int i = 0; i < warmup; ++i) {
        c->run(c->state, pool);
    }
    double *times = (double *)xcalloc((size_t)runs, sizeof(double));
    for (int i = 0; i < runs; ++i) {
        double t0 = now_us();
        c->run(c->state, pool);
        double t1 = now_us();
        double dt = t1 - t0;
        if (dt <= 0.0) {
            dt = 1e-3;
        }
        times[i] = dt;
    }
    qsort(times, (size_t)runs, sizeof(double), cmp_double);
    *median_us = percentile_sorted(times, runs, 50.0);
    *p95_us = percentile_sorted(times, runs, 95.0);
    free(times);
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [--threads N[,N...]] [--warmup K] [--runs N] [--json]\n"
            "  defaults: --threads 1,4,6,12 --warmup 5 --runs 20\n",
            prog);
}

/* Strict base-10 integer argument parser: whole string must be consumed and
 * the value must lie in [min_val, INT_MAX]. */
static int parse_int_arg(const char *s, long min_val, int *out) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < min_val || v > INT_MAX) {
        return 0;
    }
    *out = (int)v;
    return 1;
}

int main(int argc, char **argv) {
    int warmup = 5;
    int runs = 20;
    int json = 0;
    int threads_list[64];
    int n_threads_list = 0;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--json") == 0) {
            json = 1;
        } else if (strcmp(arg, "--warmup") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bench_kernels: --warmup requires a value\n");
                return 2;
            }
            if (!parse_int_arg(argv[++i], 0, &warmup)) {
                fprintf(stderr, "bench_kernels: invalid --warmup value: %s\n",
                        argv[i]);
                return 2;
            }
        } else if (strcmp(arg, "--runs") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bench_kernels: --runs requires a value\n");
                return 2;
            }
            if (!parse_int_arg(argv[++i], 1, &runs)) {
                fprintf(stderr, "bench_kernels: invalid --runs value: %s\n",
                        argv[i]);
                return 2;
            }
        } else if (strcmp(arg, "--threads") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bench_kernels: --threads requires a value\n");
                return 2;
            }
            const char *p = argv[++i];
            n_threads_list = 0;
            while (*p != '\0') {
                char *end = NULL;
                long v = strtol(p, &end, 10);
                if (end == p || v < 1 || v > 128 || n_threads_list >= 64) {
                    fprintf(stderr, "bench_kernels: invalid --threads value: %s\n",
                            argv[i]);
                    return 2;
                }
                threads_list[n_threads_list++] = (int)v;
                p = end;
                if (*p == ',') {
                    ++p;
                } else if (*p != '\0') {
                    fprintf(stderr, "bench_kernels: invalid --threads list: %s\n",
                            argv[i]);
                    return 2;
                }
            }
            if (n_threads_list == 0) {
                fprintf(stderr, "bench_kernels: empty --threads list\n");
                return 2;
            }
        } else if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "bench_kernels: unknown argument: %s\n", arg);
            usage(argv[0]);
            return 2;
        }
    }
    if (n_threads_list == 0) {
        static const int defaults[4] = {1, 4, 6, 12};
        for (int i = 0; i < 4; ++i) {
            threads_list[i] = defaults[i];
        }
        n_threads_list = 4;
    }
    if (warmup < 0 || runs < 1) {
        fprintf(stderr, "bench_kernels: warmup must be >= 0 and runs >= 1\n");
        return 2;
    }

    double macs_dense = 2.0 * (double)D_MODEL * (double)FFN_HIDDEN;
    double macs_routed = 2.0 * (double)TOP_K * (double)D_MODEL * (double)ROUTED_HIDDEN;
    double macs_decode_base = 4.0 * (double)D_MODEL * (double)D_MODEL +
                              2.0 * (double)D_MODEL * (double)FFN_HIDDEN;

    bench_case_t cases[7];
    int n_cases = 0;

    dense_f32_state_t *df32 = (dense_f32_state_t *)xcalloc(1, sizeof(*df32));
    dense_f32_init(df32);
    cases[n_cases++] = (bench_case_t){"dense_ffn_f32", df32, dense_f32_run,
                                      dense_f32_destroy, dense_f32_verify,
                                      macs_dense, -1};

    dense_i8_state_t *di8 = (dense_i8_state_t *)xcalloc(1, sizeof(*di8));
    dense_i8_init(di8);
    cases[n_cases++] = (bench_case_t){"dense_ffn_i8", di8, dense_i8_run,
                                      dense_i8_destroy, dense_i8_verify,
                                      macs_dense, -1};

    routed_f32_state_t *rf32 = (routed_f32_state_t *)xcalloc(1, sizeof(*rf32));
    routed_f32_init(rf32);
    cases[n_cases++] = (bench_case_t){"routed_ffn_f32", rf32, routed_f32_run,
                                      routed_f32_destroy, routed_f32_verify,
                                      macs_routed, -1};

    routed_i8_state_t *ri8 = (routed_i8_state_t *)xcalloc(1, sizeof(*ri8));
    routed_i8_init(ri8);
    cases[n_cases++] = (bench_case_t){"routed_ffn_i8", ri8, routed_i8_run,
                                      routed_i8_destroy, routed_i8_verify,
                                      macs_routed, -1};

    const int decode_positions[3] = {64, 128, 255};
    for (int dp = 0; dp < 3; ++dp) {
        int pos = decode_positions[dp];
        decode_f32_state_t *ds = (decode_f32_state_t *)xcalloc(1, sizeof(*ds));
        decode_f32_init(ds, pos);
        double macs_decode = macs_decode_base + 2.0 * (double)(pos + 1) * (double)D_MODEL;
        cases[n_cases++] = (bench_case_t){"decode_step_dense_f32", ds,
                                          decode_f32_run, decode_f32_destroy,
                                          decode_f32_verify, macs_decode, pos};
    }

    /* Verify multi-thread decomposition against the single-thread core path
     * using a real multi-thread pool so row partitioning, offsets, remainders,
     * and barriers are exercised. */
    pool_t verify_pool;
    if (pool_init(&verify_pool, 6) != 0) {
        fprintf(stderr, "bench_kernels: failed to start verification pool\n");
        for (int ci = 0; ci < n_cases; ++ci) {
            cases[ci].destroy(cases[ci].state);
        }
        return 1;
    }
    for (int ci = 0; ci < n_cases; ++ci) {
        cases[ci].verify(cases[ci].state, &verify_pool);
    }
    pool_destroy(&verify_pool);

#ifdef __APPLE__
    const char *platform = "macos";
#else
    const char *platform = "linux";
#endif

    if (json) {
        printf("{\n");
        printf("  \"version\": 1,\n");
        printf("  \"platform\": \"%s\",\n", platform);
        printf("  \"warmup\": %d,\n", warmup);
        printf("  \"runs\": %d,\n", runs);
        printf("  \"shapes\": {\"d_model\": %d, \"ffn_hidden\": %d, \"n_experts\": %d, "
               "\"top_k\": %d, \"expert_hidden\": %d, \"n_heads\": %d, "
               "\"head_dim\": %d, \"max_seq_len\": %d},\n",
               D_MODEL, FFN_HIDDEN, N_EXPERTS, TOP_K, ROUTED_HIDDEN,
               N_HEADS, HEAD_DIM, MAX_SEQ);
        printf("  \"threads_sweep\": [");
        for (int ti = 0; ti < n_threads_list; ++ti) {
            printf("%s%d", ti == 0 ? "" : ", ", threads_list[ti]);
        }
        printf("],\n");
        printf("  \"results\": [\n");
    } else {
        printf("platform=%s warmup=%d runs=%d threads_sweep=", platform, warmup, runs);
        for (int ti = 0; ti < n_threads_list; ++ti) {
            printf("%s%d", ti == 0 ? "" : ",", threads_list[ti]);
        }
        printf("\n");
    }

    int first_result = 1;
    for (int ti = 0; ti < n_threads_list; ++ti) {
        int threads = threads_list[ti];
        pool_t pool;
        if (pool_init(&pool, threads) != 0) {
            fprintf(stderr, "bench_kernels: failed to start thread pool (%d threads)\n",
                    threads);
            return 1;
        }
        for (int ci = 0; ci < n_cases; ++ci) {
            bench_case_t *c = &cases[ci];
            double median_us = 0.0, p95_us = 0.0;
            bench_measure(c, &pool, warmup, runs, &median_us, &p95_us);
            double ops_per_sec = median_us > 0.0 ? 1e6 / median_us : 0.0;
            double gmac_per_sec = c->macs_per_op * ops_per_sec / 1e9;

            if (json) {
                if (!first_result) {
                    printf(",\n");
                }
                first_result = 0;
                printf("    {\"name\": \"%s\", \"threads\": %d",
                       c->name, threads);
                if (c->pos >= 0) {
                    printf(", \"pos\": %d", c->pos);
                }
                printf(", \"warmup\": %d, \"runs\": %d, "
                       "\"median_us\": %.3f, \"p95_us\": %.3f, "
                       "\"ops_per_sec\": %.3f, \"macs_per_op\": %.0f, "
                       "\"gmac_per_sec\": %.4f}",
                       warmup, runs, median_us, p95_us, ops_per_sec,
                       c->macs_per_op, gmac_per_sec);
            } else {
                printf("%-24s pos=%-4d threads=%-2d median_us=%10.3f "
                       "p95_us=%10.3f ops_per_sec=%12.3f gmac_per_sec=%8.4f\n",
                       c->name, c->pos, threads, median_us, p95_us,
                       ops_per_sec, gmac_per_sec);
            }
        }
        pool_destroy(&pool);
    }

    if (json) {
        printf("\n  ]\n}\n");
    }

    for (int ci = 0; ci < n_cases; ++ci) {
        cases[ci].destroy(cases[ci].state);
    }
    return 0;
}
