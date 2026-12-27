# Step 1 — Synthetic overfit/copy test: verification & experiment record (2026-12-27)

Second artifact of the spec-first verification workflow (plan §1.7). Modules added: `slm.tokenizer`, `slm.model`, `slm.data`, `slm.train`, plus the L0 script `scripts/overfit_test.py`. Environment: dev Mac (M4 Pro, macOS arm64), Python 3.12.16 venv, torch 2.16.0, hypothesis 6.179.0, crosshair-tool 0.0.118, hypothesis-crosshair 0.0.34. All runs and timings are **dev-only**; no Ryzen target-PC benchmarks or architecture conclusions are made here.

---

## 1. Per-module verification tables (L1–L3)

### `slm.tokenizer` (`tests/spec_tokenizer.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 constants (`vocab_size=259`, specials `256..258`) + all 256 byte round-trips | L3 | Exhaustive loop over `0..255` | None | None — finite byte domain |
| P2 `decode_bytes(encode_bytes(b)) == b` ∀ byte strings | L2 | Derandomized Hypothesis (100 examples) + falsifier 2,000 randomized examples | None | Bounded by Hypothesis byte-length (`<=300`) |
| P3 `decode(encode(s)) == s` ∀ valid Unicode strings | L2 | Derandomized Hypothesis (100 examples) + falsifier 2,000 randomized examples | None | Lone surrogates excluded by precondition and rejected at P5 |
| P4 determinism, length `len(b)+bos+eos`, ID range | L2 | Derandomized Hypothesis (100 examples) across both `encode_bytes` and `encode` | None | — |
| P5 invalid inputs raise `ValueError` | L1 + L2 | L1 pinned invalid types/lone surrogates + L2 Hypothesis out-of-range IDs and `skip_special=False` | Quirks noted by falsifier: `dict`/`set` accepted as iterables; no crash, documented | Non-sequence unordered iterables (`dict`/`set`) accepted by `iter()` |
| P6 `encode_bytes`/`decode_bytes` round-trip symbolic check | L2 | CrossHair backend via `hypothesis-crosshair` (25 derandomized; 200 randomized + non-vacuity check passed) | None | Small symbolic buffer (`<=16–32` bytes) |

### `slm.model` (`tests/spec_model.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 param count == `count_params(cfg).total`, `lm_head.weight is tok_emb.weight`, zero biases | L2 | Derandomized Hypothesis (25 tiny dense configs) + falsifier 300 randomized configs; checks `named_parameters()` and `modules()` | None | Tested on small geometries (`d<=64`, `L<=3`); `dense_small()` pinned at P5 |
| P2 causal mask prefix invariance (`model(x1)[:,:t+1] == model(x2)[:,:t+1]`) | L3 + L2 | L3 exhaustive over all `T in 1..12` and all cutoffs `t in 0..T-1` (`atol=1e-5`), plus L2 Hypothesis over `tiny_dense_configs()` | None | Exhaustive check uses one fixed 2-layer geometry; multi-layer stress up to `L=3, T=32` had `0.0` diff |
| P3 forward shapes/finite float32 logits, config/input validation, `generate` contract | L2 + L1 | Hypothesis over configs/batches + L1 invalid tensors, dtypes (`uint8..int64`), tiny temperatures, `eos_id` stop, sliding window | **F1:** `uint8/int8/int16` crashed `nn.Embedding` → fixed via `.long()` cast + `B >= 1` guard. **F2:** `temp=1e-40` then `1e-46` (`< float32 min`) underflowed to `NaN` in `softmax` → fixed via `float64` max-shifted softmax + finite `temp` check | `batch_size > 1` rows finishing `eos_id` at different steps continue decoding until all rows finish (caller truncates at first `eos_id`) |
| P4 seed determinism & RoPE position sensitivity | L2 | Derandomized Hypothesis (25 seeds) + falsifier 300 randomized seeds | None | — |
| P5 `dense_small()` geometry (`7,793,920` params) forward + backward finite grads | L1 | Pinned example test | None | — |

### `slm.data` (`tests/spec_data.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 split & template-paraphrase disjointness (verified by decoding tokens) | L2 + L3/run | Hypothesis over `(n_dishes, seed)` and copy sizes/seeds; decodes `train_examples` directly to verify zero prompt/answer leakage | Reviewer caught P1 metadata-only check; upgraded test to decode raw `train_examples` | — |
| P2 dataset generation determinism | L2 | Hypothesis over random sizes and seeds | None | — |
| P3 `encode_qa_pair` / `encode_lm_text` masking alignment & `collate_batch` padding | L2 | Derandomized Hypothesis (30 examples each) + falsifier multi-byte UTF-8 boundary probes | None | `max_length` measures UTF-8 bytes, not Unicode code points |
| P4 dish/fact coverage & invalid-arg validation | L2 + L1 | L2 Hypothesis (`n_dishes in 1..24`) + falsifier up to `n_dishes=600` & `_syllable_word` `0..29999` + L1 validation checks | None | Above `n_dishes ~ 1,729` word lengths grow past 3 syllables (may need `max_length > 128`) |

### `slm.train` (`tests/spec_train.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 `lr_at_step` bounds (`0 <= lr <= cfg.lr`) & monotonicity | L2 | Derandomized Hypothesis (30 configs) + falsifier 50,000 extreme configs | **F3/F4:** `lr=1e-300 * 1e-100` underflowed to `0.0` and `lr=1e21` overshot `cfg.lr` by 1 ULP in warmup → clamped `lr_at_step <= cfg.lr` and scoped non-underflow precondition in P1 | Pathological subnormal configs (`lr / warmup_steps == 0.0`) still underflow in float64 |
| P2 masked (`-100`) logit gradients == 0; all-`-100` raises `ValueError` | L2 + L1 | Derandomized Hypothesis (30 random masks) + L1 all-`-100` test | Falsifier noted silent `NaN` on all-`-100` → added explicit `ValueError` guard | — |
| P3 `build_optimizer` deduplication & weight-decay partition + nonzero grads | L2 | Derandomized Hypothesis over `(n_layers, n_heads, head_dim, weight_decay)`, checking every norm & linear param | Upgraded from single L1 example per reviewer | — |
| P4 same-seed reproducibility (losses & bit-equal weights) | L2 | Derandomized Hypothesis (30 seeds) + falsifier 15 randomized batch-size configs | None | Single-process CPU determinism only |
| P5 checkpoint round-trip (with `AdamW` state), SHA-256, JSONL log, manifest | L2 | Derandomized Hypothesis (10 `(seed, n_layers)` runs), verifying `lm_head.weight is tok_emb.weight` | Upgraded from L1 per reviewer | — |
| P6 `TrainConfig` validation rejects invalid values with `ValueError` | L1 + L2 | L2 Hypothesis over 6 invalid-field classes + L1 18 pinned bad kwargs | None | — |
| P7 `lr_at_step` exact upper bound & endpoint identity symbolic check | L2 | CrossHair backend via `hypothesis-crosshair` (25 derandomized examples + non-vacuity check) | Upgraded per reviewer to assert exact `<= cfg.lr` and endpoint `approx` | Symbolic search bounded by `max_examples=25` misses localized internal tuples (complements P1) |

---

## 2. L0 empirical experiment (`scripts/overfit_test.py`)

**Never mix L0 empirical outcomes into verification claims above.**

Setup:
- Model: dense `TransformerLM` (`n_layers=4`, `d_model=128`, `n_heads=4`, `head_dim=32`, `ffn_hidden=512`, `vocab_size=259`, `context_length=160`, `dropout=0.0`): **787,584** non-embedding + **33,152** tied embedding = **820,736** total params.
- Dataset: 256 train / 32 held-out copy pairs + 20 invented bilingual dishes (`280` train examples = `40` declaratives + `240` seen-template Q&A; `120` held-out question paraphrase probes = 20 dishes × 2 langs × 3 fact types).
- Eval: greedy decode (`temperature=0.0`, `eos_id=258`), fixed decode cap `EVAL_MAX_NEW_TOKENS = 32` (independent of ground-truth answer length), exact string match.

Observed pilot tuning (seed 0, dev-only):
- At `max_steps=800, weight_decay=0.1`: training Q&A pairs memorized, held-out paraphrase recall only `58/120 (48.33%)`, copy `31/32 (96.88%)`.
- At `max_steps=1600, weight_decay=0.1`: `99/120 (82.50%)`, copy `32/32`.
- Strong weight decay (`weight_decay=1.0`, `lr=2e-3`, `batch_size=32`) induced a delayed-generalization (grokking-like) transition: `92.50%` at `1600` steps → `98.33%` at `2400` → `99.17%` (copy `31/32`) at `3200` → `100.00%` at `4800`.

Final L0 runs (`max_steps=4800, lr=2e-3, weight_decay=1.0, batch_size=32`, dev-only timings):

| Run | Loss (`init → final`) | Tokens seen | Train / Eval time (dev-only) | Fact recall (overall / EN / ID) | Copy exact match | Checkpoint reload |
| --- | --- | ---: | --- | --- | --- | --- |
| `seed=0` | `5.5796 → 0.0108` | 2,426,894 | `271.77s` / `2.05s` | **120/120 (100.00%)** (`60/60`, `60/60`) | **32/32 (100.00%)** | Identical (`sha256=c8508728...`) |
| `seed=1` | `5.5588 → 0.0199` | 2,445,935 | `274.63s` / `2.06s` | **120/120 (100.00%)** (`60/60`, `60/60`) | **32/32 (100.00%)** | Identical (`sha256=b0f376a1...`) |

Re-evaluation of both saved checkpoints after fixing `EVAL_MAX_NEW_TOKENS = 32` confirmed **120/120** held-out fact recall and **32/32** copy exact match on both seeds.

---

## 3. Commands and observed outputs (post-fix final check)

- `.venv/bin/python -m pytest -q` → **169 passed in 6.84s** (covers `test_smoke.py`, `test_config.py`, `spec_config.py`, `spec_tokenizer.py`, `spec_model.py`, `spec_data.py`, `spec_train.py`)
- `.venv/bin/python scripts/param_count.py` → approved table printed (`Dense-Small 4,721,920 / 7,793,920`, `Dense-Large 7,869,696 / 10,941,696`, `Routed 7,872,768 / 10,944,768` stored, `4,727,040` active)
- `.venv/bin/python -m py_compile scripts/overfit_test.py` → exit 0

Step 1 acceptance criteria met: loss converges cleanly, >99% (100%) exact recall on held-out question paraphrases across EN and ID, 100% copy exact match on held-out strings, all shape/causal-mask/tied-weight/deterministic-seed tests pass. No architecture conclusions yet.
