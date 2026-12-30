# `SPEC-CAP-1` — Capacity & Recall Diagnostic Pilot: Stage 1A & 1B (L0, dev-only)

Date: 2026-12-30
Status: **Stage 1A & 1B seed-0 screen complete** (`Dense-Small`, `4M` tokens, Apple M4 Pro `dev-only` timings; `test_splits_evaluated=False`; disjoint namespace `capacity_pilot_v1`).
Code & specs: `src/slm/capacity_pilot.py`, `scripts/capacity_pilot.py`, `tests/spec_capacity_pilot.py` (`13 passed`, P1–P5 L1/L2).
Artifacts (git-ignored): `artifacts/capacity_pilot/capacity_pilot_1ab_report.json`, `artifacts/capacity_pilot_1ab_s0.log`.

---

## 1. Setup

- **Fixed nested evaluation set (`capacity_pilot_v1`, disjoint from Step 5/7):** `48` `train_sft` dishes (`384` SFT QA pairs), `24` `dev_seen` dishes (`192` seen probes), `24` `dev_unseen` dishes (`192` unseen probes), balanced across `lang_condition ∈ {en, id, both}`.
- **Stage 1A (Load vs Repetition Screen):** `L ∈ {75, 150, 300, 600, 1200}` pretraining dishes (`300–4,800` facts) at fixed `4,000,000` tokens (`1,953` steps, `bs=8`, `ctx=256`, `lr=1e-3`), document-granular zero-straddle packing (`straddled_fact_docs=0`, `fact_docs_dropped=0`), constant `19,200` total recipe docs (`~22.6–23.1%` recipe-token share; `occ/dish = 256, 128, 64, 32, 16`).
- **Stage 1B (Exposure-Matched Interference Control):** `75` dishes (`300` facts) vs `1,200` dishes (`4,800` facts), both held at **exact `16` complete occurrences/dish** (`8` EN + `8` ID for `both`). Limitation recorded per spec: `L=75@16` has `1.4%` recipe-token share (`56,809` recipe tokens, `98.6%` filler) vs `23.1%` (`923,646` recipe tokens) for `L=1200@16`.
- **SFT:** `4` epochs over the fixed `384` SFT pairs (`lr ∈ {1e-4, 3e-4, 1e-3}` selected on `dev_seen` QA LM loss).

---

## 2. Headline Results (`Dense-Small`, seed `0`, `dev_seen` `N=192`, L0 empirical)

Weighted chance floor: `0.0317`.

| Run (`load / facts`) | Occ / dish | Recipe tok (%) | `pre_sft` `direct` | `pre_sft` `cloze` | `sft_lr` | `post_sft` `direct` | `post_sft` `cloze` (margin) | `post_sft` `gen` (EOS) | `post_sft` `gold_copy` | `unseen` `cloze` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1A L=75` (`300`) | `256` | `909k (22.7%)` | **`88.02%`** | `3.65%` | `1e-4` | `84.90%` | **`16.15%`** (`-2.73`) | `5.21%` (`1.00`) | `1.04%` | `2.60%` |
| `1A L=150` (`600`) | `128` | `905k (22.6%)` | **`91.67%`** | `3.12%` | `1e-4` | `91.15%` | **`14.58%`** (`-2.49`) | **`8.85%`** (`1.00`) | `3.12%` | `5.21%` |
| `1A L=300` (`1,200`) | `64` | `905k (22.6%)` | **`90.62%`** | `3.12%` | `1e-4` | `87.50%` | `11.46%` (`-2.85`) | `4.69%` (`0.99`) | `5.21%` | `5.21%` |
| `1A L=600` (`2,400`) | `32` | `909k (22.7%)` | **`72.92%`** | `4.17%` | `3e-4` | **`29.17%`** | `9.90%` (`-2.97`) | `6.25%` (`1.00`) | `3.12%` | `2.08%` |
| `1A L=1200` (`4,800`) | `16` | `924k (23.1%)` | `17.71%` | `2.60%` | `1e-4` | `8.33%` | `3.65%` (`-1.96`) | `1.04%` (`1.00`) | `1.04%` | `3.12%` |
| `1B L=75` (`300`) | `16` | `57k (1.4%)` | `28.65%` | `6.25%` | `1e-4` | `17.71%` | `5.73%` (`-2.12`) | `4.69%` (`0.98`) | `2.60%` | `3.12%` |

---

## 3. Dish-Clustered Paired Bootstrap 95% CIs (`post_sft dev_seen` vs `L=1200, occ=16`, `2,000` resamples over `24` dishes)

| Contrast vs `1A L=1200 (occ=16)` | `direct_completion` Δ [95% CI] | `held_out_cloze` Δ [95% CI] | `free_form_gen` Δ [95% CI] |
| --- | ---: | ---: | ---: |
| `1A L=75 (occ=256)` | **`+76.56 pp`** `[+67.71, +84.39]` | **`+12.50 pp`** `[+6.25, +19.27]` | **`+4.17 pp`** `[+0.52, +7.83]` |
| `1A L=150 (occ=128)` | **`+82.81 pp`** `[+75.52, +89.06]` | **`+10.94 pp`** `[+3.12, +17.72]` | **`+7.81 pp`** `[+3.12, +11.98]` |
| `1A L=300 (occ=64)` | **`+79.17 pp`** `[+71.88, +86.46]` | **`+7.81 pp`** `[+3.12, +12.50]` | `+3.65 pp` `[+0.00, +7.29]` |
| `1A L=600 (occ=32)` | **`+20.83 pp`** `[+14.57, +27.08]` | **`+6.25 pp`** `[+1.56, +11.46]` | **`+5.21 pp`** `[+2.08, +8.85]` |
| `1B L=75 (occ=16)` | `+9.38 pp` `[+0.00, +19.27]` | `+2.08 pp` `[-2.60, +6.77]` | **`+3.65 pp`** `[+1.04, +6.77]` |

---

## 4. Cross-Lingual Breakdown & Pre→Post SFT Transitions (`dev_seen`)

### Pre-SFT `direct_completion` (`matched` / `both` / `cross_lingual`; `ingredient_a` has no other facts in prefix)

| Run | Overall | `matched` | `both` | `cross_lingual` | `ingredient_a` (`matched / both / XL`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1A L=75 (256)` | `88.0%` | `100.0%` | `100.0%` | `64.1%` | `100% / 100% / 75%` |
| `1A L=150 (128)` | `91.7%` | `100.0%` | `100.0%` | `75.0%` | `100% / 100% / 94%` |
| `1A L=300 (64)` | `90.6%` | `100.0%` | `100.0%` | `71.9%` | `100% / 100% / 62%` |
| `1A L=600 (32)` | `72.9%` | `89.1%` | `85.9%` | `43.8%` | `88% / 62% / 44%` |
| `1A L=1200 (16)` | `17.7%` | `25.0%` | `14.1%` | `14.1%` | `25% / 6% / 19%` |
| `1B L=75 (16)` | `28.6%` | `34.4%` | `31.2%` | `20.3%` | `25% / 38% / 0%` |

### Pre→Post SFT Transitions (`retained / gained / lost / stayed_wrong`, out of `192`)

| Run (`sft_lr`) | `direct_completion` (`ret / gain / lost / wrong`) | `held_out_cloze` (`ret / gain / lost / wrong`) |
| --- | ---: | ---: |
| `1A L=75 (1e-4)` | `163 / 0 / 6 / 23` | `1 / 30 / 6 / 155` |
| `1A L=150 (1e-4)` | `172 / 3 / 4 / 13` | `2 / 26 / 4 / 160` |
| `1A L=300 (1e-4)` | `164 / 4 / 10 / 14` | `1 / 21 / 5 / 165` |
| `1A L=600 (3e-4)` | **`50 / 6 / 90 / 46`** *(severe SFT forgetting)* | `0 / 19 / 8 / 165` |
| `1A L=1200 (1e-4)` | `9 / 7 / 25 / 151` | `0 / 7 / 5 / 180` |
| `1B L=75 (1e-4)` | `26 / 8 / 29 / 129` | `2 / 9 / 10 / 171` |

---

## 5. Key Diagnostic Conclusions (L0, seed-0 screen)

1. **Primary storage bottleneck is under-exposure (`occ < 32–64`), NOT parameter capacity:**
   - `Dense-Small` (`4,721,920` non-embedding params, per `runs[].params`) scored **`90.6%` pre-SFT direct completion (`100%` matched/bilingual, `71.9%` cross-lingual)** at a load of `1,200` facts and `64` occurrences, and `72.9%` at `2,400` facts and `32` occurrences.
   - Holding exposure at `16` occurrences while cutting load 16× (`Stage 1B: 75 vs 1,200` dishes) gives only a modest `+10.9 pp` pre-SFT (`+9.4 pp` post-SFT) direct-completion lift and `+2.1 pp` cloze lift (CI crosses zero), whereas raising exposure `16 → 64–128` raises direct completion by **`+73–74 pp`** (`17.7% → 90.6–91.7%`).
   - In frozen Phase 1 Step 5/7 (`4M` tokens), half of `dev_seen` dishes had only `1–8` occurrences and the maximum was `32` — sitting right below/on the exposure knee.
2. **Even when facts ARE stored (`91.7%`), there is a massive Knowledge-to-QA Extraction Gap (`91.7% → 14.6% cloze / 8.9% gen`):**
   - Pre-SFT `held_out_cloze` is at chance (`3.1%`) even when `direct_completion` is `91.7%`.
   - SFT over `48` declarative-only `train_sft` dishes (`384` QA pairs) unlocks `100%` EOS compliance but only extracts `11.5–16.2%` cloze (`4.7–8.9%` gen) from `85–91%` stored declarative facts — classic declarative-storage vs QA-extraction misalignment.
3. **SFT LR forgetting:** At `L=600`, `sft_lr=3e-4` wiped out `90/140` stored facts (`direct_completion: 72.9% → 29.2%`), while `sft_lr=1e-4` kept `85–91%` intact at `L=75/150/300`.
4. **Stop-Go status (`SPEC-CAP-1`):** Stage 1A/1B exceeded both the `+5 pp` multi-seed confirmation trigger and the `>15 pp` Stage 1C gate (`direct_completion` spread `+79–83 pp`; `held_out_cloze` spread `+12.5 pp`).

---

## 6. Multi-Seed Confirmation (`Dense-Small`, seeds `{0, 1, 2}`, L0 empirical, dev-only)

Per `SPEC-CAP-1` stop-go rules and Step 2 of `docs/reviews/2026-12-30-research-assessment.md`, the four informative contrasts (`1A L=300@64`, `1A L=600@32`, `1A L=1200@16`, and `1B L=75@16`) were repeated on seeds `{1, 2}` (`37m46s` dev-only for 8 new runs; seed `0` reused via `--resume`). Seed variation (mean ± SD, `ddof=1`) is reported separately from within-seed dish-clustered bootstrap 95% CIs (`2,000` resamples over the `24` `dev_seen` dishes).

### 3-Seed Mean ± SD (`dev_seen` `N=192`, `ddof=1`)

| Condition | Chosen `sft_lr` (`s0, s1, s2`) | `pre_sft` `direct` | `post_sft` `direct` | `post_sft` `cloze` | `post_sft` `gen` | `unseen` `cloze` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `1A L=300@64` (`1,200` facts) | `1e-4, 1e-4, 1e-4` | **`94.10% ± 3.66%`** | **`92.88% ± 4.73%`** | **`13.54% ± 4.54%`** | **`4.86% ± 1.83%`** | `3.99% ± 1.08%` |
| `1A L=600@32` (`2,400` facts) | `3e-4, 1e-4, 1e-4` | **`74.65% ± 4.43%`** | `53.12% ± 21.27%` | **`8.33% ± 1.56%`** | `3.99% ± 2.10%` | `2.08% ± 0.52%` |
| `1B L=75@16` (`300` facts) | `1e-4, 1e-4, 1e-4` | `29.86% ± 9.69%` | `19.79% ± 8.02%` | `6.08% ± 0.60%` | `5.03% ± 1.08%` | `3.47% ± 2.10%` |
| `1A L=1200@16` (`4,800` facts) | `1e-4, 3e-4, 1e-4` | `12.50% ± 4.63%` | `5.73% ± 2.60%` | `3.99% ± 1.59%` | `2.08% ± 1.38%` | `4.51% ± 1.97%` |

*(Per-seed `pre_sft direct`: `L=300@64`: `90.6 / 93.8 / 97.9%`; `L=600@32`: `72.9 / 79.7 / 71.4%`; `1B L=75@16`: `28.6 / 20.8 / 40.1%`; `L=1200@16`: `17.7 / 8.9 / 10.9%`. At `L=600@32`, seeds `1` and `2` picked `sft_lr=1e-4` and retained `69.8%` and `60.4%` post-SFT direct completion vs `29.2%` on seed `0` at `sft_lr=3e-4`.)*

### 3-Seed Paired Contrasts vs `1A L=1200@16` (Cross-Seed Mean ± SD + Within-Seed Dish-Clustered 95% CIs)

| Contrast vs `1A L=1200@16` | `pre_sft direct` Δ | `post_sft direct` Δ | `post_sft cloze` Δ | `post_sft gen` Δ |
| --- | ---: | ---: | ---: | ---: |
| `1A L=300@64` | **`+81.60 ± 7.59 pp`** *(all 3 CIs > +65 pp)* | **`+87.15 ± 6.94 pp`** *(all 3 CIs > +71 pp)* | **`+9.55 ± 3.01 pp`** *(all 3 CIs > +2 pp)* | `+2.78 ± 1.08 pp` |
| `1A L=600@32` | **`+62.15 ± 7.96 pp`** *(all 3 CIs > +46 pp)* | `+47.40 ± 23.77 pp` *(all 3 CIs > +14 pp)* | `+4.34 ± 1.83 pp` | `+1.91 ± 3.39 pp` |
| `1B L=75@16` | **`+17.36 ± 10.24 pp`** *(all 3 CIs > +2 pp)* | **`+14.06 ± 7.67 pp`** *(all 3 CIs ≥ 0 pp)* | `+2.08 ± 1.04 pp` | `+2.95 ± 2.17 pp` |

**Multi-seed confirmation conclusion:** Both effects replicate across all 3 seeds:
1. **Exposure dominates:** raising `16 → 64` occurrences lifts `pre_sft direct` by **`+81.6 ± 7.6 pp`** and `post_sft cloze` by **`+9.55 ± 3.01 pp`** (`13.5%` vs `4.0%`, all 3 seeds' 95% CIs strictly positive).
2. **Load/interference (and filler-share) is smaller but consistently positive across all 3 seeds:** `1B L=75@16` beats `1A L=1200@16` by **`+17.4 ± 10.2 pp`** on `pre_sft direct` (every seed's 95% CI > 0).
3. **`L=600@32` (`74.7% ± 4.4%` pre-SFT direct) and `L=300@64` (`94.1% ± 3.7%` pre-SFT direct)** are confirmed as stable, low-variance Stage 1C operating points for comparing `Dense-Small`, `Dense-Large`, `Routed-Learned`, `Routed-Hash`, and `Routed-Random`.

