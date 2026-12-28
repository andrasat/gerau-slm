# Step 2 — CPU throughput pilot + C-core kernels: verification & dev-only pilot record (2026-12-27)

Third artifact of the spec-first verification workflow (plan §1.7). Modules added/extended: `slm.routing`, `slm.model` (static `KVCache` + routed FFN wiring), `slm.quant`, `slm.bench`, `native/` freestanding C11 microkernels (`slm_kernels.{h,c}`, `test_kernels.c`, `bench_kernels.c`, `Makefile`), and `scripts/bench_cpu.py`. Environment: dev Mac (M4 Pro, macOS arm64), Python 3.12.16 venv, torch 2.16.0, Apple clang 21.0.0.

**Critical benchmark firewall:** Every timing and throughput figure below was measured on the dev Mac and is **dev-only**. The mandatory **Ryzen 5 3600 target-PC gate has NOT been run yet** (`ryzen_target_gate_ran: false`); Step 7 run-count caps and authoritative 100 tok/s / quantization decisions remain blocked until the target-PC run completes.

---

## 1. Per-module verification tables (L1–L3)

### `slm.routing` (`tests/spec_routing.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 gates in `(0, 1]`, row sum `1.0`, `top_k` distinct experts (learned/hash/random) | L2 | Derandomized Hypothesis (25 examples) + falsifier 800 randomized + extreme-logit regressions | **F1:** `[200, 0]` underflowed fp32 softmax to `0.0`; **L2:** `[200, 0, 50]` lost ordering after softmax; **F7:** `N=0` emitted NaN; **F10:** `HashRouter` coerced floats → select `topk` on raw logits, clamp `min=1e-30`, reject `N=0` and non-int `token_ids` | Unbounded `x=1e30, W=1e38` still overflows fp32 softmax to NaN |
| P2 `HashRouter` purity, zero params, context independence | L3 | Exhaustive over vocab `0..63` for `(5,2)`, `(4,3)`, `(2,2)` + falsifier int64 extreme probes | None | Bounded to probed salt/expert shapes |
| P3 `RandomRouter` zero params & seed reproducibility | L2 | Derandomized Hypothesis (25 examples × 3 sequential calls) | None | Depends on call-shape sequence by design |
| P4 Switch `aux_loss` exact formula, parameter count, sparse oracle equivalence, selected-expert grads | L2 | Derandomized Hypothesis (25 examples) + falsifier 250 randomized + reviewer upgrade | Reviewer **M4** noted `aux_loss` formula & expert grads were not asserted → upgraded test to check exact `coef*K*sum(f*P)` and per-selected-expert grads | — |
| P5 `compute_routing_stats` bounds & uniform effective count | L2 + L1 | Derandomized Hypothesis (25 examples) + uniform pinned check | None | — |

### `slm.model` KV-cache & routed wiring (`tests/spec_model.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 param count == `count_params` (`-router_params` for hash/random), tied weights, zero bias | L2 | Derandomized Hypothesis across dense & routed configs | None | Small test geometries; approved geometries pinned at P5 |
| P2 causal mask prefix invariance (`T in 1..12`) | L3 + L2 | Exhaustive `T in 1..12` + Hypothesis over `tiny_any_configs(deterministic_router=True)` | Upgraded per reviewer **L7** to cover routed configs too | Exhaustive check uses one fixed 2-layer geometry |
| P3 shapes, finite logits, all integer dtypes, tiny/overflow temperatures, `eos_id`, sliding window | L2 + L1 | Hypothesis + L1 edge regressions | **F5:** `temperature=10**400` raised `OverflowError` → caught and converted to `ValueError` | Multi-row `eos_id` keeps generating until all batch rows finish |
| P4 determinism, shared per-seed trunk/expert init (§1.3), RoPE order | L2 | Derandomized Hypothesis across seeds & router controls | Reviewer **M1** caught `LearnedRouter` RNG advance breaking shared init across controls → captured/restored RNG in `_init_weights` and initialized `router.gate` last | — |
| P5 approved `dense_small`, `dense_large`, `routed("learned")`, `routed("hash")` backward | L1 | Pinned example tests (`7,793,920`, `10,941,696`, `10,944,768`, `10,939,648`) | None | — |
| P6 incremental `KVCache` decode == full forward (`atol=1e-5`), `generate(use_cache=True)` parity | L2 | Derandomized Hypothesis + falsifier 120 randomized examples (dense, learned, hash) | None | Cross-model `KVCache` reuse with identical geometry cannot be detected |
| P7 `kv_bytes` formula, overflow & batch-mismatch rejection, `reset()` | L2 | Derandomized Hypothesis across configs & batch sizes | None | — |

### `slm.quant` (`tests/spec_quant.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 `QuantizedRoutedFFN` int8 range `[-127, 127]`, finite output, bounded error `< 0.15` | L2 | Derandomized Hypothesis (15 examples) + falsifier 150 randomized zero/normal checks | Reviewer **M5** caught `abs() <= 127` tautology for `-128` → replaced with `(-127 <= q) & (q <= 127)` | Custom-buffer constructor does not validate tensor shapes if caller supplies mismatched tensors directly |
| P2 dense & routed int8 end-to-end KV-cache consistency, weight reduction (`d >= 64`), wrong-type/bad-ctor rejection | L2 + L1 | Upgraded per reviewer **H2** to full Hypothesis across `(is_routed, d_model, n_layers, router_type, quantize_linear, seq_len, seed)` | **F9:** missing `QuantizedRoutedFFN` ctor checks → added; PyTorch `quantize_dynamic` per-tensor activation quant broke KV parity (`0.0318` diff) → custom per-token `_DynamicInt8Linear` preserves `atol=1e-4` | Unties `lm_head` from fp32 `tok_emb` (~3.12 MB extra int8 table vs tied fp32); on x86_64 AVX2 `torch._int_mm` may fall back to slower `int32` |
| P3 `dense_small` & `routed("learned")` weight bytes & `check_quantization_parity` | L1 | Pinned approved-scale parity + mixed ignored-batch test | **F4:** mixed `all_-100` batch crashed & `.training` state mutated → skipped empty-valid batch & restored `.training` in `finally` | Invalid non-int/out-of-range targets in parity helper propagate PyTorch `IndexError`/`RuntimeError` |

### `slm.bench` (`tests/spec_bench.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 protocol constants (`(64,128,256)`, `100`, `5`, `20`, `(4,6,12)`) | L3 | Exact pinned check | None | — |
| P2 `percentile` & `summarize_latencies` vs `numpy.percentile` oracle | L2 | Derandomized Hypothesis (50 examples) + falsifier 1,000 randomized examples | **F6:** `vals[lo]*(1-frac)+vals[hi]*frac` inverted `p95 < median` by 1 ULP at `1e12` → fixed to `vals[lo] + frac*(vals[hi]-vals[lo])` | — |
| P3 input validation (`bad_q`, `NaN/Inf`, non-pos latencies, `10**400`, empty) & `get_rss_bytes > 0` | L1 + L2 | Upgraded per reviewer **H3** with Hypothesis invalid-input strategy + L1 pinned overflow/ordering checks | **F5:** `10**400` raised `OverflowError` → converted to `ValueError` | `get_rss_bytes()` measures peak RSS (`ru_maxrss`) on macOS vs current RSS (`/proc/self/statm`) on Linux |
| P4 `benchmark_model_decode` smoke contract | L1 | Pinned tiny smoke check (`decode_total_tokens == 8`, finite summaries, thread restore) | Upgraded per reviewer **L7** | Timings themselves are L0 only |

### `native/` C inference kernels (`tests/spec_native.py` + `native/tests/test_kernels.c`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| Standalone C safety & freestanding check | L1 + ASan/UBSan | `make -C native test` (`-fsanitize=address,undefined -Wall -Wextra -Werror`) + reviewer `-Wpedantic` & TSan checks; zero OS headers in `native/core/` | **L1:** `NaN/Inf` UB in `slm_quantize_row_i8` → guarded `isfinite`/`isnan` before `(int8_t)` cast | CBMC bounded model checking not installed/run on dev Mac |
| P1–P2 `slm_rms_norm_f32` & `slm_rope_apply_f32` vs PyTorch | L2 | Hypothesis `ctypes` differential parity (`atol=1e-5`) | Reviewer **H1** caught conditional `make lib` missing rebuilds → `_load_lib()` now always invokes `make lib` | — |
| P3 `slm_quantize_row_i8`, `slm_matvec_{f32,i8}`, `slm_dense_ffn_{f32,i8}` vs PyTorch | L2 + L1 | Hypothesis `ctypes` differential parity (`atol=1e-4` fp32, `<0.10` rel int8) + half-to-even pinned regression | **F3:** `lroundf` diverged from `torch.round` on `62.5` → switched to C11 `nearbyintf` | — |
| P4 `slm_routed_ffn_{f32,i8}` vs PyTorch `RoutedFFN` (`top_k in {2,3}`, distinct logits) | L2 + L1 | Hypothesis `ctypes` differential parity (`out_indices`, `out_gates`, output) + extreme-logit `[200,0,50]` regression | **F2:** `torch.topk` tie order on equal logits is unspecified (`[2,1]` vs `[2,0]`) → scoped P4 to distinct logits; **M2:** router select moved before softmax in C; **M6:** added `c_gates2` parity check | Equal-logit tie order remains unspecified in `torch.topk` |
| P5 `slm_decode_step_dense_f32` multi-step KV decode vs PyTorch `TransformerBlock` | L2 | Hypothesis `ctypes` differential parity (`atol=1e-4`) across `seq_len 1..8` | None | Int8 full-layer C decode deferred to Step 5b/Step 8 |

---

## 2. L0 dev-Mac CPU throughput pilot (DEV-ONLY — NOT target numbers)

Run: `.venv/bin/python scripts/bench_cpu.py --machine-label dev-only --output artifacts/step2_bench/dev_mac_pilot.json` (total wall time `766.27s`, macOS arm64 M4 Pro, `ryzen_target_gate_ran=False`).

### Quantization smoke parity (`check_quantization_parity`, deterministic integer batches, canonical context 256)

| Variant | `fp32_loss` | `int8_loss` | `rel_loss_delta` | `argmax_agreement` | `fp32` weight bytes | `int8` weight bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_small` | 9.508362 | 9.507810 | 0.000058 | 0.946429 | 31,194,061 | 20,225,051 |
| `dense_large` | 9.434840 | 9.434196 | 0.000068 | 0.928571 | 43,796,845 | 23,434,847 |
| `routed_learned` | 9.491232 | 9.489556 | 0.000177 | 0.964286 | 43,798,721 | 23,433,423 |

### PyTorch CPU decode highlights (batch 1, greedy, static KV cache, `decode=100`, dev-only)

Selected `prompt=64` rows (full 54-row sweep in `artifacts/step2_bench/dev_mac_pilot.json`):

| Variant | Precision | Threads | `median_tok_s` | `p95_tok_s` | TTFT median (ms) | KV bytes (`ctx=256` canonical) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dense_small` | `fp32` | 4 / 6 / 12 | 902.96 / 808.02 / 664.86 | 809.21 / 779.17 / 655.70 | 2.67 / 2.81 / 2.95 | 3,145,728 |
| `dense_large` | `fp32` | 4 / 6 / 12 | 621.97 / 519.93 / 431.37 | 586.56 / 497.93 / 368.18 | 3.72 / 4.21 / 4.38 | 5,242,880 |
| `routed_learned` | `fp32` | 4 / 6 / 12 | 803.54 / 628.43 / 521.10 | 795.10 / 621.04 / 515.30 | 5.51 / 7.93 / 12.90 | 3,145,728 |
| `dense_small` | `int8` | 4 / 6 / 12 | 133.26 / 136.17 / 120.03 | 131.79 / 133.39 / 117.29 | 6.29 / 8.84 / 12.12 | 3,145,728 |
| `dense_large` | `int8` | 4 / 6 / 12 | 93.19 / 88.62 / 78.04 | 82.72 / 88.09 / 77.86 | 9.45 / 14.00 / 19.34 | 5,242,880 |
| `routed_learned` | `int8` | 4 / 6 / 12 | 126.95 / 121.83 / 106.82 | 126.51 / 120.97 / 106.60 | 11.18 / 17.10 / 26.35 | 3,145,728 |

### C-core microbenchmark highlights (`native/build/bench_kernels`, post-fix clean build, `warmup=5 runs=20`, dev-only)

| Threads | `dense_ffn_f32` (`256×1024`) | `dense_ffn_i8` (`256×1024`) | `routed_ffn_f32` (`2-of-5 × 512`) | `routed_ffn_i8` (`2-of-5 × 512`) | `decode_step_dense_f32` (`pos=64/128/255`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 309.0 µs | **20.0 µs** (26.2 GMAC/s) | 276.0 µs | **22.0 µs** (23.8 GMAC/s) | 444.0 / 454.0 / 466.5 µs |
| 4 | **112.5 µs** | 40.0 µs | **136.5 µs** | 68.0 µs | **192.0 / 195.0 / 198.5 µs** |
| 6 | 124.5 µs | 61.5 µs | 149.0 µs | 104.5 µs | 208.5 / 210.5 / 213.5 µs |
| 12 | 136.5 µs | 109.0 µs | 231.5 µs | 202.5 µs | 316.0 / 312.0 / 310.5 µs |

Pilot observations (dev-only):
1. **C-core feasibility confirmed:** On 1 thread, `dense_ffn_i8` (`20 µs`) and `routed_ffn_i8` (`22 µs`) are >12× faster than scalar C `fp32` (`~276–309 µs`).
2. **Thread-pool crossover:** For tiny `256×1024` / `256×512` `int8` matvecs (`~20 µs`), `pthread` barrier synchronization adds ~20–80 µs overhead, so `threads=1` beats `4/6/12` for `int8` kernels, whereas `fp32` benefits up to 4 threads before oversubscription hurts at 12. Future C core v1 (`Step 5b`) should allow configurable `threads=1` or persistent-layer barriers rather than per-op wakeups.
3. **PyTorch `int8` overhead:** PyTorch `_DynamicInt8Linear` is ~6–7× slower than PyTorch `fp32` on dev-Mac due to per-op Python dispatch + activation quantization overhead vs tuned BLAS, reinforcing `plan §1.8`'s decision to rely on `native/` C kernels for the 100 tok/s int8 inference path.

---

## 3. Final post-fix verification commands & Ryzen target gate

Commands run after all reviewer fixes:
- `make -C native clean && make -C native all` → zero warnings under `-Wall -Wextra -Werror`; `test_kernels: all checks passed` (ASan/UBSan)
- `.venv/bin/python -m pytest -q` → **202 passed in 14.24s** (covers `spec_config`, `spec_tokenizer`, `spec_model`, `spec_data`, `spec_train`, `spec_routing`, `spec_quant`, `spec_bench`, `spec_native`, `test_smoke`, `test_config`)
- `./native/build/bench_kernels --threads 1,4,6,12 --warmup 5 --runs 20 --json` → 28 valid JSON rows
- `scripts/bench_cpu.py --machine-label ryzen-target` on macOS → rejected with exit 2 (enforces x86_64 Linux + full protocol)

### Mandatory Ryzen 5 3600 target-PC gate (open item)
When on the Ryzen target PC (`Linux x86_64`, Python 3.12):
```bash
git pull
make -C native clean && make -C native all ARCH_FLAGS="-mavx2 -mfma"
.venv/bin/python scripts/bench_cpu.py --machine-label ryzen-target --output artifacts/step2_bench/ryzen_target_pilot.json
```
- **Gate status:** Blocks **Step 7** run-count caps and any 100 tok/s / quantization throughput conclusions.
- **Unblocked on dev:** **Step 3** (synthetic controlled task + fast routing comparison harness validation on dev) may proceed per plan Step 2.
