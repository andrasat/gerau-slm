# SPEC-IMM-WHOLE-S2 — Staged Stage-2 BPE collision curriculum for whole-name discrimination

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-WHOLE`](../../experiments/2026-12-31-whole-name-curriculum.md)
(`9405b38`) and Astra's causal/shortcut audit
[`SPEC-IMM-MECH`](../../experiments/2026-12-31-query-routing.md) (`4f29740`).
**Preserves all negative findings of `SPEC-IMM-WHOLE` untouched:** putting
`1/3 same_first + 1/3 same_last + 1/3 disjoint` from step 0 blocked Phase-2
nucleation altogether (`curric_whole_8192` stayed in Phase-1 set-copying at
`u_stage1 nll=0.725`, `0/16` 8w on all collision banks), whereas uniform
Stage-1 training (`curric_baseline_8192`) nucleated cleanly at step
`2,048 → 3,072` (`128/128, 16/16 8w` on `tr_disjoint`/`u_stage1`/`u_entity`)
via a last-subtoken shortcut (`62/128, 0/16 8w` on `zs_same_last`).

No change to the [canonical design](2026-12-20-cooking-slm-design.md),
model architecture (`Dense-Small`), locked 12k byte-BPE tokenizer, or sealed
recipe splits.

## Question

Preserving **exact successful uniform Stage-1 training (`0 → 4,096`)** so the
induction circuit nucleates first, then introducing **actor-frequency-balanced,
low-partner-predictability, expanded shared-ending and shared-opening BPE
collision pressure (`1/3 same_first + 1/3 same_last + 1/3 disjoint`) ONLY
during Stage 2 (`4,096 → 8,192`)**, does `Dense-Small` recruit whole-name
discrimination across **all 12 EN and 12 ID evaluation frames** on:
1. **Trained-actor held-out combinations** (`tr_same_first`, `tr_same_last`,
   `tr_disjoint` — never co-occurring in Stage 1 or Stage 2),
2. **Background-seen zero-shot actors** (`bg_zs_same_first`,
   `bg_zs_same_last`, `bg_zs_disjoint` — present in Stage 1A background
   stories, never in binding training, zero cross-length suffix leakage), and
3. **Genuinely background-unseen novel names** (`novel_zs_same_first`,
   `novel_zs_same_last`, `novel_zs_disjoint` — 0 occurrences in Stage 1A
   background stories and 0 in training, disjoint initials and suffixes
   across all BPE lengths, 100% seen BPE subtokens),

measured by **both unrestricted full-vocabulary top-1 and forced-choice
accuracy**, **complete 4-way sets**, and **complete 8-way counterfactual sets**
(both mention orders × both value assignments × both query directions), while
preserving bilingual learning and all external regressions?

## Pools, actor-frequency balance, partner predictability & cross-length audit

1. **Stage-1 actor pool (`20` background-seen len-2 actors — preserved from `SPEC-IMM-WHOLE`):**
   `Rara, Sara, Tara, Yara, Budi, Rudi, Yudi, Lina, Rina, Wina, Jaya, Maya, Anisa, Anwar, Bambang, Bayu, Mega, Mila, Tania, Tono`.
   Uniform non-forbidden actor-pair sampling across `OPEN_ACTOR_FRAMES[lang][:4]` (`4` frames/lang).
2. **Stage-2 expanded regular `10 × 8 = 80` actor grid (`len=2` in both `""` and `" "`):**
   - **10 Initials:** `B, G, J, L, M, R, S, T, W, Y`
   - **8 Suffixes:** `ara, udi, ala, ayu, ori, oni, eda, oki`
   - Yields **`356` allowed `same_last` pairs** (nearly **40×** the 9 existing
     pairs!), **`276` allowed `same_first` pairs**, and **`2,516` allowed
     `disjoint` pairs** after removing the `12` reserved `tr_*` eval pairs.
   - **Actor-frequency & partner-predictability control:** at every Stage-2
     actor slot, draw `e1` uniformly from all `80` grid actors (`1/80` exact),
     then draw `e2` uniformly from allowed partners of `e1` (uniform across
     all partners for `curric_baseline_8192`; uniform within i.i.d. `1/3
     same_first / same_last / disjoint` for `curric_whole_s2_8192`), and
     randomize `(e1, e2)` order 50/50. Every actor has `8–9` same-last
     partners and `6–7` same-first partners → **marginal actor-frequency ratio
     `max / min <= 1.20` and max conditional partner probability
     `max_{a,b} P(b | a) <= 0.08`** in BOTH arms (verified directly on decoded
     Stage-2 packed rows in L3 preflight).
3. **Strictly separated 3-tier evaluation actors & zero cross-length suffix leakage:**
   - **Tier A — Trained held-out pairs (`12` pairs inside `S2_GRID`, NEVER
     co-occurring in Stage 1 or Stage 2):**
     - `tr_same_first`: `Rara/Rudi`, `Budi/Bala`, `Jori/Joni`, `Teda/Toki`
     - `tr_same_last`: `Rara/Sara`, `Budi/Yudi`, `Bori/Mori`, `Loni/Woni`
     - `tr_disjoint`: `Rara/Budi`, `Sara/Loni`, `Tara/Goki`, `Yudi/Mala`
   - **Tier B — Background-seen zero-shot actors (`10` Stage 1A actors, NEVER
     in Stage 1 or Stage 2 binding training; `Lia/Nia` removed after cross-length
     audit caught `'ia'` in len-3 `Kurnia/Nadia`):**
     `Mira, Raka, Rani, Sekar, Kira, Jaka, Yani, Miko, Kiki, Jason`.
     - `bg_zs_same_first`: `Raka/Rani`, `Mira/Miko`, `Kiki/Kira`, `Jaka/Jason`
     - `bg_zs_same_last`: `Kira/Mira` (`ira`), `Jaka/Raka` (`aka`), `Rani/Yani` (`ani`)
     - `bg_zs_disjoint`: `Mira/Raka`, `Rani/Sekar`, `Kira/Miko`, `Kiki/Jaka`
     - L3-verified: **0 suffix leaks** of `ira, aka, ani` against ALL training
       actors (Stage 1 ∪ Stage 2), ALL non-eval Stage 1A background actors of
       **ANY BPE length (`len=1, 2, 3, 4+`)**, and all `200` entity keys/lang.
   - **Tier C — Genuinely background-unseen novel names (`4 × 4 = 16` names):**
     `CHNP × (asa, oma, ali, ado)` → `Casa/Hasa/Nasa/Pasa`, `Coma/Homa/Noma/Poma`,
     `Cali/Hali/Nali/Pali`, `Cado/Hado/Nado/Pado`.
     - `novel_zs_same_first`: `Casa/Coma`, `Hasa/Hali`, `Noma/Nado`, `Pali/Pado`
     - `novel_zs_same_last`: `Casa/Hasa`, `Noma/Poma`, `Cali/Nali`, `Hado/Pado`
     - `novel_zs_disjoint`: `Casa/Homa`, `Nali/Pado`, `Cali/Pasa`, `Hado/Noma`
     - L3-verified: **0 occurrences** in Stage 1A background corpus (case-insensitive),
       **0 occurrences** in training, **0 initial leaks** (`C, H, N, P`) and
       **0 suffix leaks** (`asa, oma, ali, ado`) against ALL training actors
       and ALL Stage 1A background actors across **ALL BPE lengths**, yet 100%
       seen BPE token IDs in both initial (`""`) and medial (`" "`) positions.
4. **Entity keys, open targets, and frames:** unchanged (`200` 1-tok entity
   keys/lang, `240` open targets/lang, `4` Stage-1 actor frames → `12` Stage-2
   actor frames + `4` entity frames/lang). All `SPEC-IMM-S` names
   (`Hana, Joko, Dimas, Nisa, Adit`) remain strictly excluded.

## Three matched seed-0 arms (`8,192` steps × `8 × 256`, single cosine LR)

All three arms start from bit-for-bit identical `step_0` weights (seed 0),
use the exact same uninterrupted `TrainConfig(max_steps=8192)` single cosine
LR schedule (no restart), and share **bit-for-bit identical `supervised_tokens`,
`record_ids`, Stage 1A background placement, and frame exposure** across all
`65,536` packed rows:

| Arm | Stage 1 (`0 → 4,096`) | Stage 2 (`4,096 → 8,192`) |
|---|---|---|
| `curric_control_8192` | Uniform Stage-1 contexts, disjoint query actor, i.i.d. 50/50 value | Collision-balanced `80`-grid contexts + entity contexts, disjoint query key, i.i.d. 50/50 value |
| `curric_baseline_8192` | Uniform Stage-1 binding (**shared bitwise checkpoint + AdamW state at step `4,096`**) | Uniform non-forbidden pairs from the `80`-actor grid + `200` entity keys, true binding |
| `curric_whole_s2_8192` | **Identical Stage-1 `step_4096` checkpoint + AdamW state** | Balanced `1/3 same_first + 1/3 same_last + 1/3 disjoint` from the exact same `80`-actor grid + identical entity scenes, true binding |

## Evaluation ladder (CPU, BOS, no EOS, ties fail)

Evaluated at steps `0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192`
(checkpoints saved at `0, 2048, 4096, 6144, 8192`). Every bank balances both
query directions into complete 8-row counterfactual sets and reports **both
forced-choice and unrestricted full-vocab top-1** (prompts, 4-way, and complete
8-way counterfactual sets), plus NLL, pair copy mass, and exact top-2:
- **All 9 actor collision banks (`tr_*`, `bg_zs_*`, `novel_zs_*`):** **`24`
  complete 8-row sets (`192` prompts = `48` fours = `24` eights; `12` EN +
  `12` ID)** covering **ALL 12 EN frames and ALL 12 ID frames 1-to-1**, with
  separate `s1_frames` (`0..3`, `8` eights) and `s2_frames` (`4..11`, `16`
  eights) subtotals!
- **Coverage & transfer banks (`16` complete 8-row sets = `128` prompts each):**
  `u_stage1`, `u_entity`, `heldout_1tok_open`, `dbl0_familiar_object`,
  `heldout_1tok_obj`.
- **Novel wording & external regressions:** `SPEC-IMM-R` `primary`
  (`transfer_object`, `transfer_cooking_ing`, `h2/208`), and at step `8,192`:
  `SPEC-IMM-S`, `SPEC-IMM-Q`, and Stage A fresh primary (`/128`).

## Predeclared decision rules (seed-0 screen → seeds 1, 2 replication)

1. **Trained whole-name discrimination across all 12 frames:**
   `curric_whole_s2_8192` achieves `>= 85%` (`>= 164/192`) unrestricted top-1
   prompt accuracy AND `>= 18/24` unrestricted complete 8-way counterfactual
   sets on **all three** of `tr_same_first`, `tr_same_last`, and `tr_disjoint`
   (positive EN and ID on all three, and `>= 10/16` 8-way on `s2_frames`),
   beating `curric_baseline_8192` by `>= +8/24` unrestricted 8-way sets on
   `min(tr_same_first, tr_same_last)` without losing `> 2` 8-way sets on
   `tr_disjoint` or `u_entity`.
2. **Zero-shot whole-name generalization trigger (seeds `1, 2` replication):**
   Rule 1 passes AND `curric_whole_s2_8192` achieves `>= 75%` (`>= 144/192`)
   unrestricted top-1 prompt accuracy AND `>= 12/24` unrestricted 8-way sets on
   **both** `same_first` and `same_last` in **at least one** zero-shot tier
   (`bg_zs_*` or `novel_zs_*`), beating both `curric_baseline_8192` and
   `curric_control_8192` by `>= +8/24` unrestricted 8-way sets on
   `min(same_first, same_last)` in that tier, with no regression `> 4` prompts
   on Stage A (`/128`) or `SPEC-IMM-S` word order vs `curric_baseline_8192`.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_whole_name_s2.py`):** verify cross-length
  suffix/initial zero-leakage checks, 12-frame 1-to-1 eval coverage, Stage-2
  uniform actor-frequency & low partner-predictability bounds, exact 3-way
  `supervised_tokens` equality, exact optimizer+model step-4096 branch
  equivalence against uninterrupted training, and `s1_frames`/`s2_frames`
  counterfactual scoring.
- **L3 (preflight):** finite audit over all `3 × 65,536` packed rows.
- **L0 (dev-only):** stored locally in `artifacts/immersion_whole_name_s2/`
  (gitignored).
