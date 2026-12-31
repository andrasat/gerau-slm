# SPEC-IMM-OPEN — open-key, open-value, open-frame bilingual binding

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-IND`](../../experiments/2026-12-31-induction-emergence.md)
(`6f8922b`), which showed scaling copy targets `24 → 240` flipped `Dense-Small`
to **`128/128` (`32/32` four-way)** on unseen zero-repeat scenes and
**`64/64` (`16/16` four-way = `100%`, `m=0.534`) on zero-shot held-out target
objects**, while keeping keys at 20 actors and frames at 4 templates kept
zero-shot actor binding at `39/64` (`3/16` four-way) and novel-wording
transfer at `10/208`. No change to the
[canonical design](2026-12-20-cooking-slm-design.md), architecture,
tokenizer, or sealed recipe splits.

## Question

Applying the exact scaling law that solved zero-shot target generalization to
**keys (`20 → ~275` keys/lang)** and **wording frames (`4 → 16` diverse
everyday + cooking frames/lang)** simultaneously — under zero repeats and
strict packed-row conditional unpredictability — does `Dense-Small` snap
**both QK key matching and OV value copying** into token-agnostic circuits
that generalize zero-shot across:
1. Completely held-out actors (`Mira, Raka, Rani, Sekar`) × held-out targets
   (`milk/water`, `broth/juice`, `egg/cake`, `bread/mango`) (`familiar_object`),
2. Completely held-out single-token keys (`cup, bowl, plate, pan`) × held-out
   targets (`heldout_1tok`),
3. Completely held-out novel wording (`transfer_object`) and bilingual
   cooking-fact ingredient binding (`transfer_cooking_ing`), and
4. Frozen external diagnostics (`SPEC-IMM-S` non-numerical actor–object recall
   with held-out actors `Hana, Joko, Dimas, Nisa` and novel verbs
   `pours/cuts/holds/lifts`, plus bilingual word order and Stage A)?

## Two matched seed-0 arms (4,096 steps × 8 × 256)

Interleave **50% intact Stage 1A bilingual immersion background** (1,024
locked passages cycled in rounds) with **50% unique non-repeating two-entity
scenes** (~`150,000` scenes total, 0 duplicates in BOTH arms). Within the
stream, sample independently and equally across:
- **Actor-key scenes (50% of stream):** **73 EN** (`46` len-`(2,2)` + `27`
  len-`(3,3)`) and **75 ID** (`48` len-`(2,2)` + `27` len-`(3,3)`) disjoint
  seen actors × **12 diverse EN/ID frames** (short SVO, cooking actions,
  prepositional openers, and post-value prepositional clauses — strictly
  disjoint from `EVAL_OBJ_FRAMES`, `COOKING_ING_FRAMES`, and `SPEC-IMM-S`).
- **Single-token entity-key scenes (50% of stream):** **200 disjoint
  single-token EN keys** and **200 disjoint single-token ID keys** (strictly
  disjoint from the 240 open targets, held-out keys `cup/bowl/plate/pan`, and
  held-out targets) × **4 diverse EN/ID entity frames**.
- **Open-vocabulary targets:** **240 disjoint single-token EN targets** and
  **240 disjoint single-token ID targets** (strictly disjoint from all keys
  and all held-out eval targets).

Total distinct keys per language: **273 EN / 275 ID** (13.6× `SPEC-IMM-IND`).
Total distinct wording frames per language: **16 EN / 16 ID** (4× `SPEC-IMM-IND`).

| Arm | Stream contingency | Packing & budget |
|---|---|---|
| `control_open_4096` | Exact same contexts, disjoint query key from same BPE-length bucket, independent 50/50 value | 4,096 steps × 8 × 256, MPS float32, CPU BOS eval |
| `bind_open_4096` | Exact same contexts & packed schedule, true key–value binding (`target_slot` i.i.d. 50/50) | Bit-for-bit identical packed row lengths, supervised tokens & Stage 1A placement |

**Mandatory L3 packed-row safeguards (inherited from `SPEC-IMM-IND`):**
1. Independent i.i.d. sampling of `(lang, key_type, target_slot, frame)`.
2. Zero duplicate stream texts in **both** `control_open_4096` and
   `bind_open_4096`.
3. Direct decoded packed-row conditional-predictability audit:
   - `|P(slot == 0) - 0.5| <= 0.015`,
   - `|P(slot[t] == slot[t-1]) - 0.5| <= 0.015`,
   - Every `(prev_slot, prev_lang, prev_key_type)` conditional cell
     `P(slot == 0)` within `[0.475, 0.525]`.
4. Exact 0-token per-slot length match (`control_open_4096 == bind_open_4096`).

## Evaluation ladder (CPU, BOS, no EOS, ties fail, steps `0, 512, 1024, 2048, 3072, 4096`)

1. **Unseen stream sets:** `32` unseen actor-key sets (`u_actor`) + `32`
   unseen 1-tok entity-key sets (`u_entity`), strictly excluded from training.
2. **Zero-shot key & target dissection (familiar actor frames):**
   - `train_actors × heldout_objects` (`16` four-way sets),
   - `heldout_actors × open_targets` (`16` four-way sets),
   - **Double-zero-shot `familiar_object`** (`16` four-way sets: held-out
     actors `Mira/Raka/Rani/Sekar` × held-out targets `milk/broth/egg/bread`).
3. **Double-zero-shot `heldout_1tok`** (`32` four-way sets: held-out 1-tok
   keys `cup/bowl/plate/pan` × held-out targets `milk/broth/egg/bread`).
4. **Novel-wording & cooking-fact transfer (`SPEC-IMM-R` primary):**
   - `transfer_object` (`32` four-way sets = `64` two-entity pairs, novel
     wording + held-out actors + held-out objects),
   - `transfer_cooking_ing` (`16` four-way sets = `32` two-entity pairs,
     novel bilingual cooking-dish ingredient binding),
   - Full `SPEC-IMM-R` `primary` (`104` four-way sets = `208` pairs).
5. **External regressions at step 4096:** `SPEC-IMM-S` (bilingual word order
   AND non-numerical actor–object recall on held-out actors `Hana/Joko/Dimas/Nisa`
   and novel verbs `pours/cuts/holds/lifts`!), `SPEC-IMM-Q`, Stage A fresh primary.

## Predeclared decision rule (seed-0 screen → seeds 1, 2 replication)

- **Zero-shot key + target binding breakthrough:** `bind_open_4096` achieves
  `>= 80%` on unseen stream sets AND beats `control_open_4096` by at least:
  - `+8` four-way sets on double-zero-shot `familiar_object` (`/16`) OR
    `+12` four-way sets on double-zero-shot `heldout_1tok` (`/32`), **OR**
  - `+12` two-entity pairs on novel-wording object + cooking-ingredient
    transfer (`transfer_object + transfer_cooking_ing`, `/96`, positive in
    both EN and ID).
- If triggered, replicate `control_open_4096` and `bind_open_4096` on seeds
  `1, 2` before making any multi-seed claim.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_open_binding.py`):** verify disjoint
  actor/entity/target/eval pools, exact 0-token matching across mixed-length
  buckets, zero duplicates in both arms, and decoded packed-row conditional
  unpredictability (including synthetic rejection of cyclic rows).
- **L3 (preflight):** finite audit over all 32,768 packed rows per arm.
- **L0 (dev-only):** stored locally in `artifacts/immersion_open_binding/`
  (gitignored).
