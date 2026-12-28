# Step 3 — Synthetic controlled bilingual task + fast routing comparison: verification & dev pilot (2026-12-28)

Fourth artifact of the spec-first verification workflow (plan §1.7). Modules added/extended: `slm.data` (Section 2 synthetic corpus & exact sequence packing), `slm.train` (`grad_accum_steps` + `forward_with_aux` load-balance aux loss), `slm.eval` (cloze prefix KV-cache scoring, generative QA, routing inspection), and `scripts/step3_pilot.py`. Environment: dev Mac (M4 Pro, macOS arm64), Python 3.12.16 venv, torch 2.16.0.

**Scope & benchmark firewall:** All Step 3 runs are **dev-only** 1-seed harness/routing checks on `dev_seen` and `dev_unseen` (`test_seen` and `test_unseen` untouched). No full-grid or architecture claims are made here; the Ryzen 5 3600 Step 2 gate remains open and still gates Step 7 run-count caps.

---

## 1. Per-module verification tables (L1–L3)

### `slm.data` Section 2 & packing (`tests/spec_data.py` P5–P9)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P5 1,600 dishes, 3-way splits (`800/200/200/200/200`), zero unseen in pretrain/SFT, zero seen-only in SFT | L3 | Exhaustive over all 1,600 dishes, 16,792 pretrain docs, 6,400 SFT pairs, 6,400 eval probes (plus falsifier 4 seeds) | **F5:** non-en/id docs raised `KeyError`, bad corpus `AttributeError`, negative seed accepted → added explicit `ValueError` validation | — |
| P6 200 pretraining dishes per bucket `{1,2,4,8,16,32}`, exact per-dish occurrence & language counts | L3 | Exhaustive over all 1,200 pretraining dishes (plus falsifier 4 seeds) | **F7:** per-bucket `i=0` reset skewed `en` (+120 docs) → switched to continuous `pretrain_lang_idx` giving exact `400/400/400` condition balance | At sub-4M budgets, shuffled fact docs are consumed before filler (`0` filler at `524K`) |
| P7 disjoint `pretrain`/`sft`/`dev`/`test` template families; zero prompt leakage; zero filler entity leakage | L3 | Exhaustive pairwise set + substring checks across all families and 1,000 filler docs | None | Indonesian pretrain templates still use `"tsp"`/`"tbsp"` amounts (localized in Step 4/5 review) |
| P8 near-zero attribute independence (`\|r\| < 0.10`, bias-corrected Cramér's V `< 0.10`) & multi-seed determinism | L3 + L2 | Hypothesis (`max_examples=5` across seeds `0..50`) + exhaustive pairwise checks across all 6 attribute pairs + falsifier permutation p-values | **F6:** raw categorical Cramér's V has `~0.19` finite-sample bias on `32×60` tables → upgraded P8 to bias-corrected Cramér's V (`< 0.10`); reviewer added multi-seed `@given` and `dish_syllables`/`amounts`/`filler_clauses` to `config_hash` | — |
| P9 `pack_sequences` invariants & exact `4,000,000`-token accounting | L2 + L3 | Derandomized Hypothesis (30 stream/context cases) + exact `15,625 × 256 = 4,000,000` accounting (`2,913,631` fact + `1,086,369` filler bytes) | None | — |

### `slm.train` aux loss & gradient accumulation (`tests/spec_train.py` P8)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P8 `routed("learned")` optimizes `lm_loss + aux_loss` & updates `gate.weight`; `grad_accum_steps` equivalence on dense/hash equal-length batches | L2 | Derandomized Hypothesis over `router_type in {dense, hash}` & seeds, plus `metrics.jsonl` assertion (`aux_loss > 0` and `loss == lm_loss + aux_loss`) | **F1:** `routed("learned")` Switch `aux_loss` is batch-coupled so micro-batch vs full-batch differ (`0.02`); reviewer added hash grad-accum & `aux_loss` log checks | Varying-length SFT micro-batches weight per-micro-batch means equally rather than by token count |

### `slm.eval` (`tests/spec_eval.py`)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P1 `normalize_answer` idempotence, lowercase, whitespace, trailing punctuation | L2 | Derandomized Hypothesis (25 examples) + falsifier Unicode/edge checks | None | `lang` tag reserved for Step 4 ID decimal/unit rules |
| P2 `chance_floor`, `bits_above_chance`, `bytes_per_stored_fact` math & validation | L3 + L2 | Hypothesis over `(pool_size, acc)` + pinned hand-computed oracles + `10**400` / `1e-320` regressions | **F3:** `10**400` leaked `OverflowError` → converted to `ValueError`; **F4:** `1.0 / 1e-320` overflowed → `-math.log2(chance)` | — |
| P3 cached prefix `evaluate_cloze` == brute-force full-forward log-prob; slice summaries | L2 + L1 | Hypothesis over `{dense, learned, hash}` with variable-length candidates + 1-candidate pool test + falsifier 103 randomized probes | **F2:** 1-candidate pool (`chance=1.0`) crashed `bits_above_chance` → `0.0` bits when `chance >= 1.0` | — |
| P4 `evaluate_generative_qa` & `inspect_routing` contract + hook cleanup | L2 + L1 | Hypothesis across `{dense, learned, hash}` + error-path hook-cleanup check | Upgraded from L1 per reviewer | 2D `(lang_condition, eval_lang)` cross-lingual table deferred to Step 5 harness |

---

## 2. L0 LR stability probe & fast 1-seed routing comparison (`scripts/step3_pilot.py`)

Run: `.venv/bin/python scripts/step3_pilot.py` (`seed=0`, `vocab_size=259`, `ByteTokenizer`, `pretrain_tokens=524,288` = `256` steps × `8` × `256`, `sft_steps=150`, `dev_seen=480` probes across all 6 exposure buckets, `dev_unseen=80` probes; `test_seen` and `test_unseen` untouched; all timings **dev-only**).

### Part A — Pretraining LR grid probe (`plan §6.3`, 100 steps × 2,048 tokens per point)

| Variant | LR | Init loss | Final loss | Min loss | Max loss | Spikes (`>1.25×`) | Finite | Time (`dev-only`) | Mean `eff` / `ent` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `dense_small` | `3e-4` | 5.6056 | 2.0445 | 2.0083 | 5.6065 | 0 | True | 10.26 s | — |
| `dense_small` | **`6e-4`** | 5.6056 | **1.3365** | 1.2914 | 5.6065 | **0** | True | 10.23 s | — |
| `dense_small` | `1e-3` | 5.6056 | 0.9784 | 0.9522 | 6.7329 | 1 | True | 10.33 s | — |
| `dense_small` | `3e-3` | 5.6056 | 2.3585 | 2.3460 | 9.1007 | 1 | True | 9.83 s | — |
| `routed_learned` | `3e-4` | 5.6424 | 2.0514 | 1.9913 | 5.6471 | 0 | True | 12.67 s | 4.890 / 1.587 |
| `routed_learned` | **`6e-4`** | 5.6424 | **1.1775** | 1.1320 | 5.6471 | **0** | True | 12.68 s | 4.926 / 1.594 |
| `routed_learned` | `1e-3` | 5.6424 | 0.8687 | 0.8253 | 7.4098 | 1 | True | 12.66 s | 4.901 / 1.589 |
| `routed_learned` | `3e-3` | 5.6424 | 1.7548 | 1.7548 | 8.4367 | 2 | True | 12.06 s | 4.314 / 1.460 |

**LR decision (`plan §6.3`):** `3e-3` is unstable (spikes up to `9.10`, worse final loss, lower routing diversity `eff=4.314`) and is dropped from the active pretraining baseline candidate; **`{3e-4, 6e-4, 1e-3}`** is clean and stable, with **`6e-4`** selected as the zero-spike pilot LR.

### Part B — Fast 1-seed routing comparison (`lr=6e-4`, `524,288` pretrain tokens + `150` SFT steps, dev-only)

| Variant | Non-emb (delta vs learned) | Active non-emb | Pre `dev_seen` cloze (bits) | Post `dev_seen` cloze (bits) | Post `dev_seen` gen QA | Train / SFT / Eval (`dev-only`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_small` | 4,721,920 (`0`) | 4,721,920 | 0.031 (0.048) | 0.042 (0.063) | 0.017 | 25.3s / 6.5s / 20.4s |
| `routed_learned` | 7,872,768 (`0`) | 4,727,040 | 0.013 (0.000) | 0.042 (0.057) | 0.017 | 33.9s / 10.1s / 53.8s |
| `routed_hash` | 7,867,648 (`-5,120`) | 4,721,920 | 0.010 (0.000) | 0.056 (0.123) | 0.025 | 31.5s / 9.7s / 53.0s |
| `routed_random` | 7,867,648 (`-5,120`) | 4,721,920 | 0.017 (0.003) | 0.050 (0.092) | 0.019 | 31.0s / 9.7s / 52.1s |
| `dense_large` | 7,869,696 (`0`) | 7,869,696 | 0.025 (0.050) | 0.042 (0.056) | 0.019 | 41.2s / 10.5s / 33.6s |

### Learned-router non-collapse (`dev_seen` probes, `K=5, top_k=2`)

- **Pre-SFT (`routed_learned`):** `non_collapsed=True`, `min_effective_experts=4.645` (layer 4 ID), `max_expert_share=0.297` (criterion: `min_eff > 3.0`, `max_share < 0.45`; EN `eff=4.809–4.985`, ID `eff=4.645–4.890`).
- **Post-SFT (`routed_learned`):** `non_collapsed=True`, `min_effective_experts=4.767` (layer 3 ID), `max_expert_share=0.315` (EN `eff=4.834–4.965`, ID `eff=4.767–4.914`).
- `routed_hash` (`eff=4.679–4.969`, identical pre/post) and `routed_random` (`eff=4.998–5.000`) behaved as expected.

### Runtime & scaling notes before Step 4–7

- At `524K` byte tokens (~18% of one pass through the `2.91M`-byte fact stream), accuracy sits near chance (`~0.042–0.056` vs pool floors `0.017–0.048`), as expected for a fast harness validation run.
- Dev-Mac training throughput observed at `~13–17k tok/s` (`dense_small` `25.3s`, `routed_learned` `33.9s`, `dense_large` `41.2s` for `524K` tokens). Step 4's 12k byte-BPE tokenizer will compress recipe text ~3× so `4M` tokens covers multiple exposures per dish (`2,913K` byte-tokens → `~0.9–1.0M` BPE fact-tokens + `~3M` filler).
- Cached cloze scoring on `480 + 80` probes took `~20s` (dense) / `~34s` (`dense_large`) — fast enough for full `1,600`-probe `dev_seen` runs at Step 5/7.

---

## 3. Verification commands & observed outputs

- `.venv/bin/python -m pytest -q` → **219 passed in 11.45s** (all Step 0–3 specs and tests)
- `.venv/bin/python scripts/step3_pilot.py` → exit 0, JSON saved to `artifacts/step3_pilot/pilot_report.json`, `test_seen`/`test_unseen` verified untouched
