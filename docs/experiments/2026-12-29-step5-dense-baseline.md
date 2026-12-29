# Step 5 — Dense pretraining → SFT → frozen eval harness: verification & baseline report (2026-12-29)

Sixth artifact of the spec-first verification workflow (plan §1.7, §1.4, §1.6, Step 5). Modules extended/added: `src/slm/data.py`, `src/slm/corpus.py`, `src/slm/train.py`, `src/slm/eval.py`, `scripts/step5_dense_eval.py`, and `configs/frozen_eval_manifest.json` (`manifest_sha256=d7df3a92b88dd236b27b76533167736438aa4b34058db48e261ff65ea0d5175d`). Locked tokenizer: `data/processed/tokenizer.json` (`vocab_size=12000`, `sha256=91b60984...`). Environment: dev Mac (M4 Pro, macOS arm64), Python 3.12.16 venv, CPU-only PyTorch 2.16.0.

**Scope & benchmark firewall:** All Step 5 timings are **dev-only** on the M4 Pro. Authoritative throughput/latency benchmarks and Step 7 run-count caps remain gated on the Ryzen 5 3600 Step 2 target-PC run. `test_seen` and `test_unseen` probes remained sealed and were never evaluated (`test_splits_evaluated=false`). `bits_above_chance` and `bytes_per_stored_fact` are reported on synthetic data only and omitted from all natural-data evaluations.

---

## 1. Per-module verification tables (L1–L3)

### `slm.eval` (`tests/spec_eval.py` P3–P6)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P3–P4 `align_trailing_space` BPE boundary alignment (`vocab_size > 259`), brute-force equivalence, & `NaturalEvalProbe` EN/ID quantity norm | L2 + L1 | Brute-force equivalence on `ByteTokenizer` and `ByteBPETokenizer` (`vocab=12000`), non-bool rejection (`1, 0, "true"`), whitespace/multi-space boundary tests, dummy-tokenizer `vocab_size` (`None`/`True`/missing) fallback, mixed-candidate guard, plus scripted-model `NaturalEvalProbe` EN/ID quantity checks (`"1,5 sdt"`, `"1.000 ml"`, `"1.500 tsp"`) | **F3 (falsifier + reviewer):** `rstrip(" ")` collapsed >1 trailing spaces and `int(vocab_size)` raised `TypeError` on `None` → switched to single-space peel `prompt[:-1]` with `all(not c.startswith(" "))` and strict `int` guard | `align_trailing_space` relies on single trailing space + unspaced candidates for full-concatenation identity |
| P5 `paired_bootstrap_ci` (`2,000` item & dish-cluster resamples) & `summarize_across_seeds` | L2 | Derandomized Hypothesis over binary score arrays and dish clusters + identical-pair zero-width check + exact `ddof=1` sample SD & validation tests | **F1 (falsifier):** unscaled `(v - mean)**2` raised `OverflowError` for `[1e155, 0.0]` → added max-abs scaling before `fsum` | Cluster dict keys treat `1` and `True` as equal per Python hashing |
| P6 `cross_lingual_matrix` & `build_frozen_eval_manifest` SHA-256 determinism | L2 + L3 | Hypothesis partition invariant over arbitrary prediction lists (`sum(total) == len(preds)`), Hypothesis order-invariance over reversed/rotated/sorted synthetic probe lists, `natural_eval_sets` hashing, missing-field & non-JSON `ValueError` checks, plus L3 finite check over all 6,400 synthetic + 6,393 natural probes in `configs/frozen_eval_manifest.json` | **F2 (falsifier):** non-JSON probe fields raised `TypeError` → wrapped into `ValueError` | Manifest canonicalizes field values without runtime type-coercing malformed serializable objects |

### `slm.corpus` (`tests/spec_corpus.py` P5–P6)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| P5 `extract_natural_facts` consensus filtering (`>=0.80`, strict majority) & `build_natural_sft_and_eval` split/template isolation | L2 + L1 | Derandomized Hypothesis over `(n_agree, n_conflict, max_train, seed)` verifying strict unique-majority retention, tie/conflict discard, `train_sft` cap, and `SFT`/`DEV`/`TEST` template isolation across all 5 splits, plus validation tests (`min_consensus`, `max_train_facts`, `family_id`, `eval_templates`) | **F4 (falsifier):** `"1.500 tsp"` vs `"1.5 tsp"` failed EN QA match → stripped redundant trailing decimal zeros in `normalize_quantity_text` | Unlisted split keys are accepted if passed; natural facts use family consensus without `>=5–10×` frequency pruning yet |
| P6 `build_natural_pretrain_dataset` seen-only 50/50 EN/ID packing | L2 + L3 | Derandomized Hypothesis over `(n_seq, lang_mode, seed)` checking exact `n_seq × context_length` packing, zero `-100` masks, `en+id == budget`, `recipe+general == budget`, single-language fallback, unseen secret exclusion, unseen-only `ValueError`, and indivisible budget rejection; L3 finite check over `9,999,872`-token stream (`excluded_splits=["dev_unseen", "test_unseen"]`) | None | Natural `train_sft + dev_seen + test_seen` unique tokens (`~1.64M`) cycle `~6×` to reach `10M` tokens |

### `slm.data` & `slm.train` (`tests/spec_data.py` P3, P9; `tests/spec_train.py` P9)

| Property | Level | How checked | Counterexamples / resolution | Residual risk |
| --- | --- | --- | --- | --- |
| `slm.data` P3 `encode_qa_pair(..., align_trailing_space)` | L2 + L1 | Hypothesis over arbitrary ASCII `(prompt, answer)` (`ByteTokenizer`), `ByteBPETokenizer` `encode(prompt + answer)` identity, plus non-bool/whitespace/multi-space/dummy-`vocab_size` adversarial tests | Same single-space peel & `vocab_size` guard fix as `slm.eval` P3–P4 | — |
| `slm.data` P9 `build_pretrain_dataset` exact 4M accounting + fact/filler interleaving | L3 | Exhaustive `ByteTokenizer` 4M test (`15,625 × 256 = 4,000,000` tokens: `2,913,631` fact / `1,086,369` filler) + first-half / mid / tail fact-presence assertions | **Diagnostic bug #1:** unshuffled `streams` front-loaded all facts before a pure-filler tail → shuffled `streams[:-1]` | `streams[-1]` tail chunk remains at end to avoid mid-stream EOS insertion |
| `slm.train` P9 `train_sft_epochs` & `evaluate_lm_loss` | L2 + L1 | Derandomized Hypothesis over `(n_examples, epochs, grad_accum_steps in {1,2})`, determinism check, `model.training` (`True` & `False`) preservation, explicit token-weighted loss parity (`rel=1e-6`), `max_batches=1` truncation, and invalid-argument `ValueError` checks | None | — |

### Finite-domain schema & artifact checks (L3)

- Over all finite top-level and nested metric keys in `artifacts/step5/natural_report.json`: `bits_above_chance` and `bytes_per_stored_fact` are absent (`L3`), and `test_splits_evaluated` is `false` across `synthetic_report.json`, `natural_report.json`, and all 12 `run_summary.json` files (`L3`).

---

## 2. Diagnostic findings that shaped the Step 5 harness (L0)

Before running the final 3-seed Step 5 gate, two earlier runs exposed three pipeline issues (archived locally under `artifacts/step5_pre_interleave/` and `artifacts/step5_v2_diag/`):

1. **Pretraining stream ordering:** `build_pretrain_dataset` initially placed all `776,301` BPE fact tokens (`19.4%`) at the start and `3,223,699` BPE filler tokens (`80.6%`) at the end, causing catastrophic forgetting (`3.56%` / `3.12%` at chance). Interleaving fact and filler documents fixed this.
2. **Minibatch variance vs divergence & pretrain tuning metric:** At `batch_size=8`, a `1.25×` single-step loss ratio flagged harmless minibatch noise on all LR trials, and tuning pretrain LR on pre-SFT Q&A LM loss measured out-of-distribution Q&A prompt surprise (`lr=3e-4` chosen, `5.9%` on `bucket=32`) rather than pretraining fact retention (`lr=1e-3`, `32.4%` in-template on `bucket=32`). Switched pretrain LR tuning to `dev_seen` pretraining-domain LM loss (in-corpus seen split) and separated sustained divergence (`diverged`) from diagnostic `loss_spikes`.
3. **BPE trailing-space boundary mismatch:** `ByteBPETokenizer` merges spaces onto the following word in pretraining (`"of velgrain"` → `[' of', ' v', 'el', 'g', 'rain']`), whereas `"Q: "` + `"velgrain"` forced an isolated space token `32` (`[' ', 'vel', ...]`) unseen in pretraining. Auto-aligning trailing-space boundaries for `vocab_size > 259` unlocked pretrain-to-Q&A transfer (`3.87% → 5.50%` on `Dense-Small` seed 0).

---

## 3. Frozen evaluation manifest (`configs/frozen_eval_manifest.json`)

- **Manifest SHA-256:** `d7df3a92b88dd236b27b76533167736438aa4b34058db48e261ff65ea0d5175d`
- **Synthetic (`6,400` probes, `1,600` per split):** `dev_seen` (`385b1c48...`), `dev_unseen` (`b207d1f3...`), `test_seen` (`4e9261b1...`), `test_unseen` (`bada8f3b...`).
- **Natural (`6,393` consensus probes from `15,940` kept / `374` discarded, `oracle_agreement_ceiling=0.99999`):** `dev_seen` (`1,670`, `52a0bf00...`), `dev_unseen` (`1,533`, `70e8dd34...`), `test_seen` (`1,565`, `29098dac...`), `test_unseen` (`1,625`, `36e59b3b...`). Only `dev_seen` and `dev_unseen` were evaluated.

---

## 4. Stage 1 — Synthetic 4M-token Dense Baseline Gate (L0 empirical)

Config: `vocab=12,000`, `4,000,000` tokens (`1,953` steps, `776,301` fact / `3,223,699` filler; `EN 53.7% / ID 46.3%`), matched `977`-step LR tuning on seed `0` over `{3e-4, 6e-4, 1e-3}`, `2` SFT epochs (`6,400` shuffled pairs, `1,600` steps) tuned over `{1e-4, 3e-4, 1e-3}`, seeds `{0, 1, 2}`. Weighted chance floor across `dev_seen`: **`0.0317`** (`ingredient_a=0.03125`, `ingredient_b=0.03125`, `cook_time=0.01667`, `temp_c=0.04762`).

### LR selection (seed `0`), footprint, & per-seed train timing

| Variant | Non-emb params | Bytes / Train+SFT fact (`3,200` facts) | Pretrain LR (`dev_seen` pretrain loss, in-corpus) | SFT LR (`dev_seen` cloze acc / QA loss) | Pretrain / SFT runtime per seed (`dev-only`) |
| --- | ---: | ---: | --- | --- | ---: |
| `Dense-Small` | 4,721,920 | 5,902.40 B | `1e-3` (`0.7090` vs `0.7453` / `0.7790`) | `1e-4` (`0.0550` / `1.4489`) | `~222.5s / ~41.1s` |
| `Dense-Large` | 7,869,696 | 9,837.12 B | `1e-3` (`0.6984` vs `0.7487` / `0.7790`) | `1e-4` (`0.0462` / `1.3703`) | `~342.4s / ~64.7s` |

*(Open standardization note for Step 7: `bytes_per_stored_fact` above divides fp32 non-embedding bytes by `3,200` `Train+SFT` facts; dividing by all `4,800` pretraining-seen facts yields `3,934.93 B` / `6,558.08 B` and will be standardized before Step 7.)*

### Cross-seed summary & per-seed bootstrap CIs (`2,000` resamples, `dev_seen` / `dev_unseen`, `N=1,600`)

| Variant | Metric | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| `Dense-Small` | Pre-SFT `dev_seen` cloze | 0.0387 | 0.0537 | 0.0419 | `0.0448 ± 0.0079` |
| `Dense-Small` | **Post-SFT `dev_seen` cloze** (`bits`) | **0.0550** (`0.124`) | **0.0537** (`0.119`) | **0.0437** (`0.073`) | **`0.0508 ± 0.0062`** (`0.105`) |
| `Dense-Small` | Post-SFT `dev_unseen` cloze | 0.0331 | 0.0306 | 0.0300 | `0.0312 ± 0.0017` |
| `Dense-Small` | Post-SFT `dev_seen` gen QA | 0.0362 | 0.0475 | 0.0256 | `0.0365 ± 0.0109` |
| `Dense-Large` | Pre-SFT `dev_seen` cloze | 0.0319 | 0.0375 | 0.0413 | `0.0369 ± 0.0047` |
| `Dense-Large` | **Post-SFT `dev_seen` cloze** (`bits`) | **0.0462** (`0.075`) | **0.0462** (`0.075`) | **0.0450** (`0.074`) | **`0.0458 ± 0.0007`** (`0.075`) |
| `Dense-Large` | Post-SFT `dev_unseen` cloze | 0.0331 | 0.0362 | 0.0350 | `0.0348 ± 0.0016` |
| `Dense-Large` | Post-SFT `dev_seen` gen QA | 0.0362 | 0.0375 | 0.0344 | `0.0360 ± 0.0016` |

**Within-seed 95% CIs (`post_sft.dev_seen_cloze`):**
- `Dense-Small`: item `[0.0444, 0.0663]`, `[0.0431, 0.0656]`, `[0.0338, 0.0544]` (half-widths `1.03–1.13 pp`, well within the `≤2.5 pp` target); cluster-by-dish `[0.0425, 0.0688]`, `[0.0406, 0.0681]`, `[0.0319, 0.0569]` (cluster half-widths `~1.25–1.38 pp`, matching item CIs closely).
- `Dense-Large`: item `[0.0369, 0.0569]`, `[0.0362, 0.0563]`, `[0.0356, 0.0550]`; cluster-by-dish `[0.0356, 0.0587]`, `[0.0350, 0.0575]`, `[0.0331, 0.0587]`.
- Paired `Dense-Large − Dense-Small` (`dev_seen` cloze): `-0.0088 [-0.0231, 0.0050]` (seed 0), `-0.0075 [-0.0213, 0.0069]` (seed 1), `+0.0013 [-0.0106, 0.0131]` (seed 2) — differences are within noise at 4M tokens, with `Dense-Small` slightly higher on `bucket_32` likely due to faster convergence of the shallower `L=6` trunk within `1,953` steps.

### Exposure-bucket & cross-lingual slices (3-seed mean, post-SFT `dev_seen` cloze)

- **Exposure curves (`1x → 32x`):**
  - `Dense-Small`: `1x=0.0303, 2x=0.0316, 4x=0.0303, 8x=0.0568, 16x=0.0748, 32x=0.0797`
  - `Dense-Large`: `1x=0.0253, 2x=0.0303, 4x=0.0379, 8x=0.0518, 16x=0.0723, 32x=0.0564`
- **Cross-lingual matrix (`lang_condition -> eval_lang`, 3-seed mean):**
  - `Dense-Small`: `both->en 0.0585, both->id 0.0585, en->en 0.0435, en->id 0.0535, id->en 0.0480, id->id 0.0429`
  - `Dense-Large`: `both->en 0.0485, both->id 0.0535, en->en 0.0522, en->id 0.0460, id->en 0.0366, id->id 0.0379`
  - `both` (which receives twice as many raw occurrences per dish) outperforms single-language conditions, and cross-lingual transfer (`en->id`, `id->en`) matches same-language recall.

**Synthetic Gate Verdict (`synthetic_gate_passed=True`):** Both variants satisfy all criteria (`mean > 0.0317`, `mean < 0.99`, `bucket_32 > bucket_1`, and every seed's 95% CI lower bound `>= 0.0338 > 0.0317`). Reproducibility checks: `all_matched=True` (`4043.17s` total stage wall time, dev-only).

---

## 5. Stage 2 — Natural 10M-token Dense Runs (L0 empirical)

Config: `9,999,872` aligned tokens (`4,882` pretrain steps, `39,062 × 256` sequences; `EN 4,999,936 [50.0%] / ID 4,999,936 [50.0%]`; `recipe 76.91% / general 23.09%`; `dev_unseen` and `test_unseen` strictly excluded), matched `977`-step LR tune on seed `0`, `2` SFT epochs (`1,000` `train_sft` consensus facts, `250` steps), seeds `{0, 1, 2}`. Eval splits: `dev_seen=1,670` (`821 EN / 849 ID`), `dev_unseen=1,533` (`697 EN / 836 ID`).

### LR selection & cross-seed summary

| Variant | Pretrain LR (`dev_seen` pretrain loss, in-corpus) | SFT LR (`dev_seen` QA loss) | Pre-SFT `dev_seen` / `dev_unseen` QA loss | Post-SFT `dev_seen` / `dev_unseen` QA loss | Post-SFT `dev_seen` gen QA (Mean ± SD) | Post-SFT `dev_unseen` gen QA (Mean ± SD) | Pretrain / SFT runtime per seed (`dev-only`) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `Dense-Small` | `1e-3` (`5.1487`) | `3e-4` (`1.3569`) | `5.783 ± 0.281` / `5.843 ± 0.294` | `1.274 ± 0.072` / `1.248 ± 0.080` | **`0.1078 ± 0.0114`** (`0.0946, 0.1138, 0.1150`) | `0.1298 ± 0.0197` (`0.1076, 0.1455, 0.1363`) | `~550.7s / ~9.5s` |
| `Dense-Large` | `1e-3` (`5.2384`) | `3e-4` (`1.2942`) | `5.830 ± 0.145` / `5.883 ± 0.196` | `1.256 ± 0.033` / `1.216 ± 0.043` | **`0.1248 ± 0.0135`** (`0.1120, 0.1234, 0.1389`) | `0.1489 ± 0.0100` (`0.1376, 0.1566, 0.1526`) | `~848.0s / ~15.1s` |

**Per-language (`EN` vs `ID`), fact-type, & CI breakdowns (`post_sft` generative QA, 3-seed means):**
- **Per-language (`EN / ID`):**
  - `Dense-Small`: `dev_seen` `EN 0.1108 / ID 0.1048`; `dev_unseen` `EN 0.1607 / ID 0.1041`
  - `Dense-Large`: `dev_seen` `EN 0.1202 / ID 0.1292`; `dev_unseen` `EN 0.1779 / ID 0.1248`
- **By fact type (`dev_seen`, `Dense-Small` / `Dense-Large`):** `origin_region` `0.4375 / 0.4375`, `ingredient_quantity` `0.1051 / 0.1230`, `cook_time` `0.0588 / 0.0000`.
- **`Dense-Small` item CIs (`dev_seen`):** `[0.0808, 0.1084]`, `[0.0994, 0.1287]`, `[0.1000, 0.1305]` (cluster CIs `[0.0801, 0.1098]` .. `[0.0974, 0.1321]`).
- **`Dense-Large` item CIs (`dev_seen`):** `[0.0976, 0.1275]`, `[0.1078, 0.1395]`, `[0.1228, 0.1563]` (cluster CIs `[0.0965, 0.1271]` .. `[0.1209, 0.1584]`).
- **Paired `Dense-Large − Dense-Small` (`dev_seen` generative QA):** `+0.0174 [0.0024, 0.0329]` (seed 0), `+0.0096 [-0.0054, 0.0246]` (seed 1), `+0.0240 [0.0066, 0.0407]` (seed 2) — `Dense-Large` improves over `Dense-Small` in all 3 seeds (`+1.70 pp` mean).
- **Split-prior observation:** Because natural recipes in the 6,270-doc pool are mostly single-family entries without `≥5–10×` repetition filtering yet, both seen and unseen natural splits rely heavily on culinary quantity/region priors (especially common EN recipe quantities on `dev_unseen`: `16.07%` / `17.79%`, while pre-SFT LM loss still favors `dev_seen`: `5.783` vs `5.843` and `5.830` vs `5.883`). This cleanly motivates Step 6 (BM25 RAG over seen recipes) and the Step 7 natural-fact repetition threshold decision (`plan §3`, `§6.8`).
- **Reproducibility checks:** `all_matched=True` (`5492.99s` total stage wall time, dev-only).

---

## 6. Verification & empirical commands

### Verification commands (L1–L3)

- `.venv/bin/python -m pytest -q` → **286 passed in 11.89s** (all Step 0–5 spec & property suites, including backfilled L2 Hypothesis & L3 finite checks)
- `.venv/bin/python -m py_compile scripts/step5_dense_eval.py` → exit 0
- `git ls-files data/ artifacts/` → empty

### Empirical run commands (L0, dev-only)

- `.venv/bin/python scripts/step5_dense_eval.py --stage freeze-manifest` → exit 0 (`manifest_sha256=d7df3a92b88dd236b27b76533167736438aa4b34058db48e261ff65ea0d5175d`)
- `.venv/bin/python -u scripts/step5_dense_eval.py --stage synthetic --seeds 0,1,2` → exit 0 (`synthetic_gate_passed=True`, `all_matched=True`, `4043.17s` dev-only)
- `.venv/bin/python -u scripts/step5_dense_eval.py --stage natural --seeds 0,1,2 --resume` → exit 0 (`all_matched=True`, `5492.99s` dev-only)
