# Step 5b — Freestanding C inference core v1 (dense) + differential verification (2026-12-29)

Seventh artifact of the spec-first verification workflow (plan §1.7, §1.8, Step 5b). Modules/artifacts added: `src/slm/export.py`, `docs/weight_format.md`, `scripts/export_dense_c.py`, `native/core/slm_model.{h,c}`, `native/core/slm_bpe.{h,c}`, `native/tests/test_model.c`, `native/platforms/cli/slm_cli.c`, `native/Makefile` updates, `tests/spec_export.py`, and `tests/spec_native.py` (P6–P9). Environment: dev Mac (M4 Pro, macOS arm64), Apple Clang 21.0.0 (`-std=c11 -Wall -Wextra -Werror`), Python 3.12.16 venv, CPU-only PyTorch 2.16.0.

**Scope & benchmark firewall:** All Step 5b timings are **dev-only** on the M4 Pro. Authoritative throughput/latency measurements on the Ryzen 5 3600 target remain gated on the open Step 2 target-PC run. `cbmc` is not installed on this dev Mac (`cbmc not found`), so CBMC bounded model checking on the matmul/KV kernels remains deferred/skipped on dev Mac while all C tests run under `-fsanitize=address,undefined` (`ASan` + `UBSan`) plus adversarial Hypothesis & falsifier probes.

---

## 1. Per-module verification tables (L1–L3)

### `slm.export` (`tests/spec_export.py` P1–P3)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 `export_dense_weights` (`SLM1` 64-byte header + bit-exact fp32 payload, single tied `tok_emb`) | L2 | Derandomized Hypothesis over random `n_layers in 1..3`, `n_heads`, `head_dim`, `ffn_hidden`, `vocab_size`, `seed` checking exact byte size and elementwise array equality | None | `model.norm_f.eps` and `10000.0` stored as fp32 (`~1e-7` rounding vs fp64 Python literal) |
| P2 `export_tokenizer_bin` (`SLMT` 32-byte header + `<2i` merges) | L2 | Derandomized Hypothesis over `ByteTokenizer` (`0` merges) and trained `ByteBPETokenizer` across seeds | None | — |
| P3 Strict rejection of routed models, untied `lm_head`, invalid header/bounds, corrupt binaries | L2 + L1 | Derandomized Hypothesis (`test_p3_export_rejects_arbitrary_corruptions` over random invalid `eos_id`, random corrupt `SLM1`/`SLMT` headers/truncations) + L1 routed/untied-different/untied-equal checks | **F1–F3 (falsifier):** untied-but-equal `lm_head`, non-canonical `pad_id!=256`, and negative `rms_eps` passed Python export/inspect → added `is` tying check, canonical `{256,257,258}` check, and finite `> 0` `rms_eps`/`rope_theta` guards | — |

### `native/core` freestanding C inference engine & `slm_bpe` (`tests/spec_native.py` P1–P9, `native/tests/test_kernels.c`, `native/tests/test_model.c`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1–P5 Microkernels (`RMSNorm`, `RoPE`, `DenseFFN` fp32/int8, `RoutedFFN` fp32/int8, `decode_step_dense_f32`) | L2 | Derandomized Hypothesis differential tests (`tests/spec_native.py` P1–P5) + ASan/UBSan C suite (`test_kernels`) | None in Step 5b | CBMC unavailable on dev Mac (`cbmc not found`) |
| P6 `slm_dense_forward_token_f32` & `slm_dense_prefill_f32` full-model logits == PyTorch `TransformerLM` (`atol=1e-4`) | L2 | Derandomized Hypothesis over `n_layers in 1..4`, `n_heads`, `head_dim`, `ffn_hidden`, `vocab_size`, `prompt_len in 1..8`, `seed` + ASan/UBSan `test_model` (`test_dense_unaligned_blob` returning `-2`, `test_dense_header_overflow` with `INT32_MAX` / KV `size_t` overflow guards) | **Rev #3:** large `context_length` could wrap `kv_floats` on 32-bit targets → rejected `kv_floats == 0` / `> SIZE_MAX / (2 * sizeof(float))` in `slm_dense_parse_header` and removed `1u` fallback in `slm_cli.c` | Caller-supplied `kv_k`/`kv_v`/`scratch`/`out_logits` buffers must be float-aligned |
| P7 `slm_dense_generate_f32` greedy decode == PyTorch `TransformerLM.generate(..., use_cache=True)` (incl. `eos_id` stopping) | L2 + L1 | Derandomized Hypothesis across random dense configs + end-to-end differential parity on trained Step 5 `Dense-Small` checkpoint (`ckpt_post_sft.pt`, `vocab=12000`) + committed `export_dense_c.py` → `slm_cli` subprocess test (`test_p7_export_cli_and_slm_cli_end_to_end`) + `test_dense_generate_nonfinite_temperature` | **Rev #7:** `NaN`/`inf` temperature with `max_new_tokens=0` bypassed validation → added upfront `isfinite` check in `slm_dense_generate_f32` | — |
| P8 `slm_bpe_encode` / `slm_bpe_decode` == Python `ByteTokenizer` & `ByteBPETokenizer` | L2 + L1 | Derandomized Hypothesis over arbitrary ASCII `(1..80)` × `{add_bos, add_eos}` for both `ByteTokenizer` and BPE + `0x1C..0x1F` separator parity (`test_p8_ascii_separator_whitespace_parity`) + locked 12k BPE dev prompt checks (`"sauté 25°C ½ 🍛 ¼ ¾ ²"`, Indonesian/English/tabs/newlines) + ASan/UBSan `test_model` (`test_bpe_zero_merge_null_chunk_work`) | **F5 (falsifier):** missed Latin-1 cooking fractions/superscripts (`½`, `²`), Unicode spaces, and `chunk_work == NULL` for 0-merge `ByteTokenizer`; **Rev #1:** missed ASCII `0x1C..0x1F` matching Python `\s` → added `0xAA,0xB2,0xB3,0xB5,0xB9,0xBA,0xBC..0xBE`, full `\s` table incl. `0x1C..0x1F`, and 0-merge fast path | Non-Latin-1 word chars (Cyrillic/CJK/Arabic) differ from Python `\w` pretokenization because `native/core` omits full Unicode General Category tables |
| P9 `slm_sample_next_token` valid `[0, vocab_size)` & softmax distribution | L2 + L1 | Derandomized Hypothesis (`test_p9_sample_next_token_property_invariants` over random `vocab_size`, `temperature`, `seed`, verifying argmax/tie-break, probability normalization, and `NaN`/`-inf`/`+inf` fallbacks) + `2,000`-draw `float64` softmax parity (`atol=0.04`) | **F4 (falsifier):** `NaN` / `-inf` logits returned `-1` at `T > 0` → added finite/argmax/zero fallback keeping clean `work_probs` | — |
| Freestanding constraint (`native/core/*.{h,c}`) | L3 | Automated exhaustive scan (`test_l3_native_core_freestanding_headers_and_no_alloc`) over all `.h`/`.c` files in `native/core/`: only `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<math.h>` + local `"slm_*.h"` headers; zero `malloc`/`calloc`/`realloc`/`free` | None | — |

---

## 2. Exported real-checkpoint parity & dev-only timings (L0 empirical)

Evaluated on Apple M4 Pro (**dev-only**, single-thread scalar C11 vs PyTorch CPU reference with `torch.set_num_threads(1)`), using the trained Step 5 `Dense-Small` checkpoint (`artifacts/step5/synthetic/dense_small/seed_0/ckpt_post_sft.pt`, `vocab=12000`, `L=6`, `d=256`, `ffn=1024`) exported to `SLM1` (`31,175,744` bytes) and `SLMT` (`93,960` bytes):

- **End-to-end CLI decode parity (`"Give the ingredient A used for Kale:"`, greedy, `max_new_tokens=16`, `eos_id=258`):**
  - C CLI (`native/build/slm_cli`): `[71, 1431, 285, 6210, 326, 1446, 378, 2256, 101, 58, 307, 308, 103, 989, 258]` → `"Give the ingredient A used for Kale: rusgrain"`
  - PyTorch (`TransformerLM.generate(..., use_cache=True)`): `[71, 1431, 285, 6210, 326, 1446, 378, 2256, 101, 58, 307, 308, 103, 989, 258]` (exact token-for-token match).
- **Full-model `slm_cli --bench` vs PyTorch (dev-only, 5 warmup + 20 measured runs, `prompt_len=10`, `max_new_tokens=16` full decode forwards after prefill+sample, `kv_bytes=3,145,728`):**
  - C core (1-thread scalar fp32): TTFT median `23.89 ms` (p95 `23.98 ms`), decode median **`416.84 tok/s`** (p95 slow-tail `414.45 tok/s`).
  - PyTorch reference (1-thread Accelerate BLAS fp32): TTFT median `2.15 ms` (p95 `2.35 ms`), decode median **`790.11 tok/s`** (p95 slow-tail `750.27 tok/s`).
- **Per-kernel timings (`d_model=256, ffn_hidden=1024, n_heads=8, head_dim=32`, 1 thread, dev-only):**

| Kernel | C scalar fp32 median / p95 (`us`) | C scalar int8 median / p95 (`us`) | PyTorch 1-thread fp32 median / p95 (`us`) |
| --- | ---: | ---: | ---: |
| `dense_ffn` | 282.0 / 312.2 | 17.0 / 17.0 | 17.2 / 17.9 |
| `decode_step_dense` (`pos=64`) | 351.0 / 380.2 | — | 93.8 / 116.7 |
| `decode_step_dense` (`pos=128`) | 326.0 / 340.9 | — | 114.5 / 120.8 |
| `decode_step_dense` (`pos=255`) | 327.0 / 349.3 | — | 116.2 / 120.8 |

*(Step 8 adds routed experts, multi-threaded int8 inference, Android/WASM/embedded cross-builds, and authoritative Ryzen 5 3600 AVX2 benchmarking.)*

---

## 3. Verification & empirical commands

### Verification commands (L1–L3)

- `make -C native clean && make -C native all` → exit `0` (`-std=c11 -Wall -Wextra -Werror`, ASan/UBSan `test_kernels: all checks passed`, `test_model: all checks passed`)
- `.venv/bin/python -m pytest -q` → **299 passed in 14.00s** (all Step 0–5b suites, incl. `tests/spec_export.py` & `tests/spec_native.py`)
- `git ls-files data/ artifacts/` → empty

### Empirical run commands (L0, dev-only)

- `.venv/bin/python scripts/export_dense_c.py --checkpoint artifacts/step5/synthetic/dense_small/seed_0/ckpt_post_sft.pt --tokenizer data/processed/tokenizer.json --out-weights <tmp>/dense_small.slm1 --out-tokenizer <tmp>/tokenizer.slmt` → exit `0` (`31,175,744` + `93,960` bytes)
- `./native/build/slm_cli --weights <tmp>/dense_small.slm1 --tokenizer <tmp>/tokenizer.slmt --prompt "Give the ingredient A used for Kale:" --max-new-tokens 16 --temperature 0.0 --bench --json` → exit `0` (`decode_tok_s_median=416.8404`, `decode_tok_s_p95=414.4514`, `dev_only=true`)
- `./native/build/bench_kernels --threads 1` → exit `0`
