# SPEC-IMM-R — matched restatement and entity-binding control

Run contract, written before implementation or fitting. Addresses the
[research checkpoint](../../RESEARCH_CHECKPOINTS.md) decision after
[SPEC-IMM-Q](2026-12-31-quantity-components.md) and
[SPEC-IMM-S](2026-12-31-order-and-recall.md). No change to the
[canonical design](2026-12-20-cooking-slm-design.md), architecture,
tokenizer, optimizer, or sealed recipe splits.

## Question

Stage A checkpoints learned bilingual local word order (beating word bigrams
in Indonesian) yet failed single-sentence restatement and two-entity binding
for both amounts and plain objects. Holding architecture, tokenizer, total
budget, and exact sentence/word/token exposure fixed, does adding matched
bilingual restatement and two-entity binding scenes (`bind`) improve
in-context copying and entity binding on **held-out wording, held-out
entities, held-out number combinations, and bilingual cooking facts**,
compared with an equal-exposure non-binding control (`control`)?

## Matched training arms (`control` vs `bind`)

Start from the locked 1,024-passage Stage 1A corpus (`pilot_lock.json`) kept
completely intact as shared bilingual background (`512 EN + 512 ID`), preserving
100% of Stage 1A vocabulary and BPE token coverage. Add **288 matched
intervention passages** (`144 EN + 144 ID`, 1,312 passages total, ~22%
intervention share), split per language into:

- **Actor–object binding (64 passages/language):** 32 single-actor restatement
  passages + 32 two-actor binding passages across 4 disjoint training object
  pairs (`rice/soup`, `sugar/flour`, `oil/tea`, `apple/onion`; ID:
  `nasi/sup`, `gula/tepung`, `minyak/teh`, `apel/bawang`), 8 training actors
  in two equal-BPE-length `(2, 2)` groups (`Anisa, Arman, Bayu, Bela` vs
  `Gilang, Jaya, Kiki, Mega`), and 4 distinct wording frames per language.
  Both assignments and both queried positions (first/second) are exactly
  balanced.
- **Vessel–amount binding (80 passages/language):** 40 single-vessel
  restatement passages + 40 two-vessel binding passages across the 5-cycle
  training number pairs `{(2,3), (3,4), (4,5), (5,6), (6,2)}` (every numeral
  `2–6` appears equally often), two disjoint equal-length container–color
  groups (`red/green jar`, `white/yellow box` vs `white/yellow jar`,
  `red/green box`; ID: `toples`/`kotak` with `merah/hijau`, `putih/kuning`),
  and 2 distinct wording frames per language (`cups`/`spoonfuls`; ID:
  `cangkir`/`sendok`).

**Exact behavioral contingency isolation (`control` vs `bind`):**
In `bind`, the final sentence restates/queries an entity from the preceding
context sentence(s) in the same passage. In `control`, the **exact same
multiset of context sentences and final sentences** is paired across the
disjoint entity groups so that:
1. Every passage has **zero contradiction** (the final sentence names a
   disjoint entity not mentioned in the preceding context).
2. The final sentence's object or numeral matches the context value **50% of
   the time** in single-entity passages (eliminating both positive copying
   contingency and negative anti-repetition bias) and matches position 1 (50%)
   or position 2 (50%) uncorrelated with the queried entity in two-entity
   passages.
3. Both arms have **identical sentence multisets, identical word/numeral/entity
   counts, identical per-round BPE token histograms, and identical per-slot
   BPE token lengths (0-token difference per slot)**, producing identical
   packed row lengths, padding, per-ID exposures, and supervised token counts
   on every seed.

## Training setup

Fresh `Dense-Small`, locked 12k tokenizer, standard packed attention (retained
Stage A reference), paired seeds `0, 1, 2`, identical step-0 weights per seed,
512 updates × 8 × 256 positions (`1,048,576` input positions, ~22–23 exposures
per passage), AdamW peak `1e-3`, 50 warmup steps, float32, no autocast.
MPS float32 on M4 Pro (`--device cpu` supported); CPU evaluation at fixed
endpoint step 512. No checkpoint selection or hyperparameter tuning.

## Evaluation banks (CPU, BOS, no EOS, ties fail)

Every evaluation item uses 100% familiar words and 100% seen BPE token IDs
with single-token lossless continuation boundaries, and zero complete test
sentences appear in training. Held-out actors (`Mira, Raka, Rani, Sekar`),
held-out everyday/cooking objects (`milk/water`, `bread/mango`, `broth/juice`,
`egg/cake`), held-out vessels/colors (`blue/brown` + `cup, bowl, plate, pan`),
and held-out number pairs (`{(2,4), (4,6), (6,3), (3,5), (5,2)}`, complementary
5-cycle with equal `2–6` counts) never appear in the 288 intervention slots.

1. **Primary — Held-out novel-wording transfer bank (per language per seed):**
   - `transfer_object`: 16 four-prompt sets (`16` single-actor + `32`
     two-actor target pairs) using held-out actors, held-out objects, and
     novel wording frames.
   - `transfer_amount_seen_pairs` & `transfer_amount_novel_pairs`: 20
     four-prompt sets (`10` using training number pairs + `10` using held-out
     number pairs, each with `10` single-vessel + `20` two-vessel target pairs)
     using held-out colors, held-out containers, and novel wording frames.
   - `transfer_cooking`: 16 four-prompt sets (`8` ingredient binding + `8`
     cooking-duration binding in minutes; `16` single-dish + `32` two-dish
     target pairs) reconnecting directly to bilingual cooking facts in novel
     wording frames (disjoint from Phase 1 recipe splits and sealed manifests).
   Total primary held-out bank per seed: **`104` single-entity pairs** and
   **`208` two-entity target-specific pairs** (`104` four-way sets) across EN
   and ID.
2. **Secondary — Familiar-template sanity check (separated, NOT transfer):**
   - `familiar_object` (`8` sets/lang) and `familiar_amount` (`8` sets/lang)
     using training wording frames with held-out entities/values.
3. **External regression checks on all 6 checkpoints (unchanged frozen tests):**
   - `SPEC-IMM-S` (`scripts/immersion_order_recall.py`): bilingual SVO,
     reversed EN/ID modifier order, and non-numerical actor–object recall.
   - `SPEC-IMM-Q` (`scripts/immersion_components.py` tasks): exact prefix,
     single-amount restatement, ordering, reference change, two-vessel
     retrieval, and two-vessel comparison.
   - Stage A fresh primary bank (`128` pairs, BOS) to check retention of
     general Stage A immersion performance.

## Predeclared decision rule

Primary aggregate metric per seed: **both-correct target-specific two-entity
pairs** on the held-out novel-wording transfer bank (`/208` per seed, `/104`
per language). Report single-entity both-correct (`/104`), four-way sets
(`/104`), positive direction (`d > 0`), constant-choice rate, held-out vs
familiar number pairs, cooking-fact transfer, and familiar-template scores
separately.

Classify `bind` as showing **transferable in-context binding** only if `bind`
strictly exceeds `control` on held-out novel-wording two-entity pairs on **all
three paired seeds (`0, 1, 2`) and in both languages (`EN` and `ID`) overall**,
and does not degrade bilingual word order (`SPEC-IMM-S`) below 80%. A gain
confined to `familiar_*` templates without novel-wording transfer is explicitly
recorded as **template memorization, not transfer**.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_restatement.py`):** synthetic tests of exact
  arm matching (sentence multiset, BPE histogram, per-slot length, zero
  contradiction, 50/50 control chance rate), disjoint train/transfer vocab
  and number-pair splits, tie handling, constant-choice scoring, and reversal
  invariants.
- **L3 (preflight before fitting):** finite inventory checks over all 1,312
  passages in both arms and all evaluation probes (locked Stage 1A hashes,
  identical per-slot BPE lengths, identical per-round token histograms, zero
  unseen words/BPE IDs, zero training-sentence collisions, lossless
  single-token continuation boundaries, and identical packed budgets per seed).
- **L0 (dev-only):** all model training and scoring results, stored locally in
  `artifacts/immersion_restatement/` (gitignored). Do not commit generated
  texts, per-item outputs, or weights.
