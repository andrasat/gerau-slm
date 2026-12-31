# SPEC-IMM-CURRIC — Developmental curriculum vs. equal-compute flat open binding

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-IND`](../../experiments/2026-12-31-induction-emergence.md)
(`6f8922b`) and [`SPEC-IMM-OPEN`](../../experiments/2026-12-31-open-key-value-binding.md)
(`936452a`), which together revealed a sharp **nucleation vs. diversity
trade-off**:
- Low key/frame entropy (`20` actors × `4` frames × `240` open targets)
  finished Phase 1 by step `2,048` (`nll=0.785`) and snapped Phase-2 QK
  induction by step `3,072` (`128/128`, `32/32` four-way, `64/64 = 100%`
  zero-shot held-out targets), while keeping QK rank-20 (`39/64` on zero-shot
  actors).
- High key/frame entropy from random init (`273 EN / 275 ID` keys × `16`
  frames × `240` open targets) built strong token-agnostic Phase-1 OV
  copying (`m=0.931/0.958`, double-zero-shot `m=0.442/0.451`), but ~`50×`
  key–frame dilution kept it above the Phase-1 floor (`nll=1.000/0.913 > ln 2`)
  when cosine LR decayed at step `4,096`.

No change to the [canonical design](2026-12-20-cooking-slm-design.md),
architecture (`Dense-Small`), locked 12k tokenizer, or sealed recipe splits.

## Question

At an **identical 8,192-step budget, identical `step_0` initialization, and
identical single 8,192-step cosine LR schedule (no LR-restart confound)**:
1. Does a **2-stage developmental curriculum** — Stage 1 (`0 → 4,096`):
   low-entropy `20` actors × `4` frames × `240` open targets to nucleate QK
   induction, followed seamlessly by Stage 2 (`4,096 → 8,192`): high-entropy
   `273 EN / 275 ID` keys × `16` frames × `240` open targets — **broaden the
   nucleated QK circuit into token-agnostic open-key / open-frame binding**?
2. Does it outperform **equal-compute flat training (`8,192` steps from
   scratch on the open stream)** and a **bit-for-bit matched 2-stage control
   (`curric_control_8192`)** on unseen Stage-2 keys, double-zero-shot banks
   (`dbl0_familiar_object`, `heldout_1tok`), novel wording (`transfer_object`),
   and bilingual cooking-fact ingredient binding (`transfer_cooking_ing`)?

## Three matched seed-0 arms (`8,192` steps × `8 × 256`, single cosine LR)

All three arms start from bit-for-bit identical `step_0` weights (seed 0),
use the exact same `TrainConfig(max_steps=8192)` cosine LR schedule (peak at
step `128`, `55%` of peak at the step-`4,096` Stage-1→Stage-2 transition,
`10%` at step `8,192`), and interleave **50% intact Stage 1A bilingual
immersion background** with **50% unique non-repeating scenes**:

| Arm | Stage 1 (steps `0 → 4,096`) | Stage 2 (steps `4,096 → 8,192`) | Matching & anti-shortcut guarantees |
|---|---|---|---|
| `curric_control_8192` | `20` len-2 actors/lang × `4` frames × `240` open targets, **disjoint query actor**, independent 50/50 value | Full `SPEC-IMM-OPEN` (`273/275` keys × `16` frames × `240` targets), **disjoint query key**, 50/50 value | Bit-for-bit identical packed rows, record IDs, and supervised tokens to `curric_bind_8192` across all `65,536` rows |
| `curric_bind_8192` | Same Stage-1 contexts (`20` actors × `4` frames × `240` targets), **true binding** (`target_slot` i.i.d. 50/50) | Same Stage-2 contexts (`273/275` keys × `16` frames × `240` targets), **true binding** (`target_slot` i.i.d. 50/50) | `0` duplicate scenes across Stage 1 ∪ Stage 2 combined |
| `flat_bind_8192` | Full `SPEC-IMM-OPEN` (`273/275` keys × `16` frames × `240` targets), **true binding** | Continued full `SPEC-IMM-OPEN`, **true binding** | `0` duplicate scenes across all ~`307,000` scenes; identical 8,192-step LR curve |

**Stage-1 actor subset:** first `20` len-2 actors per language from
`pools["actor_buckets"][lang][2]` (strictly disjoint from `EVAL_ACTORS`
`Mira/Raka/Rani/Sekar` and `SPEC-IMM-S` `Hana/Joko/Dimas/Nisa`). Stage 2 adds
`+53 EN / +55 ID` new actors (including len-3 actors), `+200` single-token
entity keys/lang, and `+12` new syntactic frames/lang.

**Mandatory L3 packed-row safeguards (audited directly on decoded `input_ids`):**
1. Independent i.i.d. sampling of `(lang, key_type, target_slot, frame)`.
2. Zero duplicate stream texts across all `65,536` packed rows in **every** arm
   (including zero cross-stage duplicates between Stage 1 and Stage 2).
3. Exact 0-token per-slot length match (`curric_control_8192 == curric_bind_8192`).
4. Decoded packed-row conditional unpredictability audited on **each** stage
   separately and overall:
   - `|P(slot == 0) - 0.5| <= 0.015`,
   - `|P(slot[t] == slot[t-1]) - 0.5| <= 0.015`,
   - Every `(prev_slot, prev_lang, prev_key_type)` cell within `[0.475, 0.525]`.

## Evaluation ladder (CPU, BOS, no EOS, ties fail)

Evaluated at steps `0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192`
(checkpoints saved at `0, 2048, 4096, 6144, 8192`):
1. **`u_stage1`** (`16` four-way sets): Stage-1 `20` actors × `4` frames × open targets (verifies Stage-1 nucleation by step `4,096` and zero forgetting during Stage 2).
2. **`u_new_actors`** (`32` four-way sets): **Stage-2-only actors** (absent from Stage 1) × open targets across all `12` actor frames.
3. **`u_entity`** (`32` four-way sets): `200` 1-tok entity keys × open targets across all `4` entity frames.
4. **`train_actors_x_heldout_obj`** (`16` four-way sets): zero-shot target objects.
5. **`heldout_actors_x_open_targets`** (`16` four-way sets): **zero-shot actors** (`Mira/Raka/Rani/Sekar`) × open targets.
6. **Double-zero-shot `dbl0_familiar_object`** (`16` four-way sets): `EVAL_ACTORS × EVAL_OBJECTS` (mention-order balanced).
7. **Double-zero-shot `heldout_1tok`** (`32` four-way sets): `cup/bowl/plate/pan × EVAL_OBJECTS` (mention-order balanced).
8. **`SPEC-IMM-R` primary (`104` sets = `208` pairs):** tracking `transfer_object` (`64` pairs) and `transfer_cooking_ing` (`32` pairs).
9. **Phase-1 copy mass (`P(v1)+P(v2)`) and exact top-2 rate** on all banks above.
10. **External regressions at step `8,192`:** `SPEC-IMM-S` (word order + held-out actor–object recall on `Hana/Joko/Dimas/Nisa`), `SPEC-IMM-Q`, Stage A fresh primary.

## Predeclared decision rules (seed-0 screen → seeds 1, 2 replication)

1. **Open-key/frame Phase-2 acquisition:** an arm passes open-stream induction
   if at step `8,192` it achieves `>= 80%` (`>= 205/256`) combined prompt
   accuracy and `>= 70%` (`>= 45/64`) four-way sets on `u_new_actors + u_entity`.
2. **Zero-shot QK+OV transfer trigger (for seeds `1, 2` replication):**
   an arm passes open-stream induction AND beats `curric_control_8192` by at
   least:
   - `+8` four-way sets on double-zero-shot `dbl0_familiar_object` (`/16`) OR
     `+12` four-way sets on double-zero-shot `heldout_1tok` (`/32`), **OR**
   - `+12` two-entity pairs on `transfer_object + transfer_cooking_ing` (`/96`,
     positive in both EN and ID).
3. **Curriculum vs. flat contrast:** compare `curric_bind_8192` vs
   `flat_bind_8192` directly on open-stream induction, onset step, and
   double-zero-shot transfer at equal 8,192-step compute.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_curriculum_binding.py`):** verify disjoint
  Stage-1 / Stage-2-only / eval actor splits, zero cross-stage duplicates,
  exact 0-token matching across both stages, single-schedule LR monotonicity,
  and synthetic cyclic-row rejection.
- **L3 (preflight):** finite audit over all `65,536` packed rows per arm
  (overall and per stage).
- **L0 (dev-only):** stored locally in `artifacts/immersion_curriculum_binding/`
  (gitignored).
