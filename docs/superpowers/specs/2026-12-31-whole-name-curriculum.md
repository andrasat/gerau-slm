# SPEC-IMM-WHOLE — Controlled curriculum for whole-name BPE discrimination

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-CURRIC`](../../experiments/2026-12-31-curriculum-open-binding.md)
(`eb223f9`) and Astra's causal/shortcut audit
[`SPEC-IMM-MECH`](../../experiments/2026-12-31-query-routing.md)
(`4f29740`), which falsified whole-name matching in both `CURRIC` arms:
- `curric_bind_8192` collapsed on shared-last-token pairs (`Rara/Sara`:
  `78/128`, `1/32` fours) while acing shared-first-token pairs
  (`Raka/Rani`: `128/128`, `32/32` fours), revealing a **last-subtoken-only**
  shortcut.
- `flat_bind_8192` collapsed on shared-first-token pairs (`Raka/Rani`:
  `64/128`, `0/32` fours) while partly solving shared-last-token pairs
  (`Rara/Sara`: `85/128`, `7/32` fours), revealing a **first-subtoken-only**
  shortcut.
- `4f29740` also noted two measurement/reporting defects fixed here:
  (a) single-direction query parity in `OPEN`/`CURRIC` evals (fixed by
  evaluating **complete 8-row counterfactual sets** balancing both query
  directions), and (b) Stage A fresh primary denominator `/128` (`64 EN +
  64 ID`, not `/64`) and idempotent `report` re-runs.

No change to the [canonical design](2026-12-20-cooking-slm-design.md),
model architecture (`Dense-Small`), locked 12k byte-BPE tokenizer, or sealed
recipe splits.

## Question

Under **bit-for-bit matched training budget (`8,192` steps × `8 × 256`),
identical `step_0` initialization, identical single 8,192-step cosine LR
schedule, identical Stage 1A background placement, identical frame exposure,
and identical supervised token counts**, does explicitly introducing balanced
actor pairs sharing their first BPE token and actor pairs sharing their last
BPE token (`1/3 same_first`, `1/3 same_last`, `1/3 disjoint`) force
`Dense-Small` to learn **whole-name discrimination** across:
1. **Unseen combinations of trained actors** (`tr_same_first`, `tr_same_last`
   incl. `Rara/Sara`, `tr_disjoint` — strictly excluded from training
   co-occurrence), and
2. **Completely zero-shot held-out actors** (`zs_same_first` incl.
   `Raka/Rani`, `zs_same_last` incl. `Kira/Mira`, `Jaka/Raka`, `Rani/Yani`,
   `Lia/Nia`, `zs_disjoint` — never appearing anywhere in training, with
   all four `zs_same_last` shared suffixes unseen as training actor suffixes),

measured by **both unrestricted full-vocabulary top-1 and forced-choice
accuracy**, **complete 4-way sets**, and **complete 8-way counterfactual sets**
(both mention orders × both value assignments × both query directions), while
preserving bilingual word order, Stage A fresh primary (`/128`), `SPEC-IMM-S`,
`SPEC-IMM-Q`, and `SPEC-IMM-R` regressions?

## Disjoint actor pools & strictly separated evaluation combinations

All actors are 100% seen Stage 1A names whose initial (`""`) and medial
(`" "`) BPE tokenizations consist solely of seen Stage 1A token IDs and have
equal initial/medial BPE length (`2` or `3`). All `SPEC-IMM-S` names
(`Hana, Joko, Dimas, Nisa`, plus `Adit`) remain strictly excluded.

1. **Zero-shot held-out actors (`12` len-2 actors — NEVER in training):**
   `Mira, Raka, Rani, Sekar` (preserving `EVAL_ACTORS` intact for
   `SPEC-IMM-R`), plus `Kira, Jaka, Yani, Lia, Nia, Miko, Kiki, Jason`.
   - `zs_same_first` (4 pairs, share `ids[0]` in initial & medial):
     `Raka/Rani`, `Mira/Miko`, `Kiki/Kira`, `Jaka/Jason`.
   - `zs_same_last` (4 pairs, share `ids[-1]` in initial & medial):
     `Kira/Mira` (`ira`), `Jaka/Raka` (`aka`), `Rani/Yani` (`ani`),
     `Lia/Nia` (`ia`).
   - `zs_disjoint` (4 pairs, share neither):
     `Mira/Raka`, `Rani/Sekar`, `Kira/Miko`, `Lia/Jaka`.
2. **Stage-1 training actors (`20` len-2 actors — shared across EN & ID):**
   `Rara, Sara, Tara, Yara` (`ara`), `Budi, Rudi, Yudi` (`udi`),
   `Lina, Rina, Wina` (`ina`), `Jaya, Maya` (`aya`), plus
   `Anisa, Anwar, Bambang, Bayu, Mega, Mila, Tania, Tono`.
   Yields `10` allowed `same_first`, `9` allowed `same_last`, and `159`
   allowed `disjoint` unordered pairs after removing forbidden eval pairs.
3. **Stage-2 training actors (`66` len-2 + `45` len-3 = `111` actors):**
   Full bilingual union of seen Stage 1A len-2 (`66`, excluding the `12`
   zero-shot actors) and len-3 (`45`) actors:
   - `len=2`: `113` allowed `same_first`, `9` allowed `same_last`, `2,001`
     allowed `disjoint` pairs.
   - `len=3`: `76` allowed `same_first`, `12` allowed `same_last` (across
     `10` brand-new Stage-2 suffixes), `900` allowed `disjoint` pairs.
4. **Forbidden trained-actor evaluation combinations (`12` pairs — individual
   actors appear in training with other partners, but these 12 unordered pairs
   NEVER co-occur in ANY training scene of ANY arm):**
   - `tr_same_first`: `Bambang/Bayu`, `Rara/Rudi`, `Tania/Tara`, `Mega/Mila`.
   - `tr_same_last`: `Rara/Sara`, `Budi/Yudi`, `Lina/Wina`, `Tara/Yara`.
   - `tr_disjoint`: `Rara/Budi`, `Sara/Lina`, `Jaya/Wina`, `Maya/Tono`.
5. **Entity keys, open targets, and frames:** identical to `SPEC-IMM-OPEN` /
   `SPEC-IMM-CURRIC` (`200` 1-tok entity keys/lang, `240` open targets/lang,
   `4` Stage-1 actor frames/lang → `12` Stage-2 actor frames + `4` entity
   frames/lang).

## Three matched seed-0 arms (`8,192` steps × `8 × 256`, single cosine LR)

All three arms share bit-for-bit identical `step_0` weights (seed 0), the
exact same `TrainConfig(max_steps=8192)` cosine LR schedule (no restart),
the exact same Stage 1A background passages, and at **every stream slot**
the exact same `(lang, key_type, frame_idx, b_len, v1, v2, target_slot)`:

| Arm | Actor-pair sampling (Stage 1 & Stage 2) | Matching guarantees |
|---|---|---|
| `curric_control_8192` | Exact same collision-balanced `(e1, e2)` contexts as `curric_whole_8192`, disjoint query key from same length bucket, i.i.d. 50/50 value | Bit-for-bit identical `supervised_tokens`, frame histograms, and packed row lengths to both other arms |
| `curric_baseline_8192` | Uniform random non-forbidden actor pairs from active bucket (existing curriculum) | Bit-for-bit identical `supervised_tokens`, frame histograms, entity scenes, and packed row lengths to `curric_whole_8192` |
| `curric_whole_8192` | Balanced `1/3 same_first`, `1/3 same_last`, `1/3 disjoint` non-forbidden actor pairs (both initial & medial BPE overlap verified; both pair orderings 50/50) | Zero duplicates across Stage 1 ∪ Stage 2; exact same training budget, init, LR curve, and frame exposure |

**Mandatory L3 packed-row safeguards (audited directly on decoded `input_ids`):**
1. Zero duplicate stream scenes across all `65,536` packed rows (Stage 1 ∪ Stage 2) in every arm.
2. Zero occurrence of any of the `12` zero-shot actors anywhere in training, and zero co-occurrence of any of the `12` forbidden trained-actor pairs anywhere in training.
3. Exact integer equality of `supervised_tokens` and `record_ids` across all three arms.
4. Decoded packed-row conditional unpredictability on Stage 1, Stage 2, and combined (`|p_slot0 - 0.5| <= 0.015`, `|p_same_as_prev - 0.5| <= 0.015`, all `(prev_slot, prev_lang, prev_key_type)` cells in `[0.475, 0.525]`).
5. Decoded collision-type proportions verified directly on packed actor scenes: `curric_whole_8192` within `[0.31, 0.36]` for each of `same_first`, `same_last`, `disjoint` in both Stage 1 and Stage 2, and balanced `50/50` query direction on every collision type.

## Evaluation ladder (CPU, BOS, no EOS, ties fail)

Evaluated at steps `0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192`
(checkpoints saved at `0, 2048, 4096, 6144, 8192`). Every binding bank below
uses **16 complete 8-row counterfactual sets (`128` prompts = `32` four-way
sets = `16` eight-way sets; `64 EN + 64 ID`, balanced both query directions)**
and reports **both forced-choice AND unrestricted full-vocab top-1** (prompts,
4-way sets, and complete 8-way counterfactual sets), plus NLL, pair copy mass,
and exact top-2:
1. **Trained-actor held-out combinations (never co-occurring in training):**
   `tr_same_first`, `tr_same_last` (incl. `Rara/Sara`), `tr_disjoint`.
2. **Zero-shot held-out actors (never in training):**
   `zs_same_first` (incl. `Raka/Rani`), `zs_same_last` (`Kira/Mira`,
   `Jaka/Raka`, `Rani/Yani`, `Lia/Nia`), `zs_disjoint`.
3. **Curriculum & open-key coverage:**
   `u_stage1`, `u_new_actors`, `u_entity`, `heldout_1tok_open`
   (`cup/bowl/plate/pan × open_targets`), `dbl0_familiar_object`
   (`EVAL_ACTORS × EVAL_OBJECTS`), `heldout_1tok_obj`
   (`cup/bowl/plate/pan × EVAL_OBJECTS`).
4. **Novel wording & external regressions:**
   `SPEC-IMM-R` `primary` (`transfer_object`, `transfer_cooking_ing`, `h2/208`),
   and at step `8,192`: `SPEC-IMM-S` (bilingual word order + recall),
   `SPEC-IMM-Q`, and Stage A fresh primary (reported out of `/128`).

## Predeclared decision rules (seed-0 screen → seeds 1, 2 replication)

1. **Whole-name discrimination on unseen combinations of trained actors:**
   `curric_whole_8192` achieves `>= 85%` unrestricted top-1 prompt accuracy
   AND `>= 12/16` unrestricted complete 8-way counterfactual sets on **all
   three** of `tr_same_first`, `tr_same_last`, and `tr_disjoint` (with
   positive EN and ID performance on every bank), while beating
   `curric_baseline_8192` by `>= +6/16` unrestricted 8-way sets on
   `min(tr_same_first, tr_same_last)` without losing `> 2/16` 8-way sets on
   `tr_disjoint` or `u_entity`.
2. **Zero-shot whole-name generalization trigger (seeds `1, 2` replication):**
   Rule 1 passes AND `curric_whole_8192` achieves `>= 75%` unrestricted top-1
   prompt accuracy and `>= 8/16` unrestricted 8-way counterfactual sets on
   **both** `zs_same_first` and `zs_same_last` (beating `curric_control_8192`
   and `curric_baseline_8192` on `min(zs_same_first, zs_same_last)` by at
   least `+6/16` unrestricted 8-way sets), without regressing Stage A fresh
   (`/128`) or `SPEC-IMM-S` bilingual word order by more than 4 prompts vs
   `curric_baseline_8192`.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_whole_name.py`):** verify disjoint pools,
  initial + medial BPE collision invariants on all eval pairs, zero forbidden
  co-occurrences and zero zero-shot actors in packed streams, exact 3-way
  `supervised_tokens` equality, balanced collision-type & query-direction
  packing, batched counterfactual scorer (forced + unrestricted top-1 + ties
  fail + 4-way + 8-way exactness), and synthetic rejection of cyclic rows.
- **L3 (preflight):** finite audit over all `65,536` packed rows per arm.
- **L0 (dev-only):** stored locally in `artifacts/immersion_whole_name/`
  (gitignored).
