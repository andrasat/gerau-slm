# SPEC-IMM-IND — Phase-2 induction emergence & open-vocab identity copying

Run contract, written before implementation or fitting. Follows
[`SPEC-IMM-STREAM`](../../experiments/2026-12-31-nonrepeating-binding-stream.md)
(preserved untouched as its own condition) and adopts all packed-row
randomization and conditional-predictability safeguards. No change to the
[canonical design](2026-12-20-cooking-slm-design.md), architecture,
tokenizer, or sealed recipe splits.

## Question

`SPEC-IMM-STREAM` achieved `100.0%` Phase-1 set-copying (`128/128` exact
top-2, `93–98%` mass, NLL `9.45 → 0.82`) on unseen zero-repeat scenes by
step 2,048, but exposed two remaining barriers:
1. **Subspace copying:** 24 fixed training nouns produced only `0.05%–0.79%`
   mass on held-out objects in identical frames (`familiar_object`).
2. **No Phase-2 symmetry breaking below `ln(2) = 0.693`:** 2,048 steps ended
   right at the `ln(2)` plateau (`nll = 0.82`), with 2-token BPE-split keys
   whose position-0 and mid-sentence BPE IDs differed (`Bela`: `[66,2748]` vs
   `[2097,97]`).

Extending to **4,096 updates** with **240 open-vocabulary single-token
targets per language** (10× wider, strictly excluding all held-out eval
targets) and **independently randomized, conditionally unpredictable packed
rows**, does `Dense-Small` break below `ln(2)` into true **Phase-2
content-addressed key–value binding** and **token-agnostic identity copying**
— and does single-token identical-ID key matching (`bind_1tok_open_4096`)
separate from 2-token BPE-split actor keys (`bind_2tok_open_4096`)?

## Three matched seed-0 arms (4,096 steps × 8 × 256)

Interleave **50% intact Stage 1A bilingual immersion background** (1,024
locked passages cycled in rounds) with **50% unique non-repeating two-entity
scenes** (~`150,000` scenes total, ~`75,000` EN + ~`75,000` ID; 0 repeats in
BOTH `bind` and `control`). All three arms start from identical seed-0
`Dense-Small` weights (`torch.equal` on `step_0.pt`), locked 12k tokenizer,
standard packed attention, AdamW peak `1e-3`, 50 warmup steps, cosine decay
over 4,096 steps (`min_lr_ratio=0.1`), float32, MPS training (`--device cpu`
supported), and CPU BOS evaluation at steps **`0, 512, 1024, 2048, 3072, 4096`**.

| Arm | Key representation | Target pool | Contingency |
|---|---|---|---|
| `control_ind_4096` | 12 single-token EN/ID keys (identical ID in context & query) | 240 seen single-token EN/ID words (excl. eval targets) | Exact same contexts, disjoint query key, independent 50/50 value |
| `bind_1tok_open_4096` | Exact same 12 single-token keys & packed schedule as `control_ind_4096` | Exact same 240 open-vocab targets | True key–value binding (`target_slot` randomized i.i.d. 50/50) |
| `bind_2tok_open_4096` | 20 length-`(2,2)` actor keys (`STREAM_ACTORS`, 2-token BPE-split) | Exact same 240 open-vocab targets | True key–value binding (`target_slot` randomized i.i.d. 50/50) |

**Mandatory packed-row anti-shortcut safeguards (L3 preflight):**
1. `lang`, `target_slot`, and `frame` are sampled **independently at random**
   for every scene (zero periodic cycling!).
2. Zero duplicate texts in **both** `bind` AND `control` across all ~150,000
   packed stream scenes (`duplicates == 0` in every arm).
3. Direct L3 conditional-predictability audit on the **actual packed rows**
   (decoding every packed stream scene from `input_ids`, never trusting IDs):
   - Global `|P(slot == 0) - 0.5| < 0.01`,
   - Consecutive-scene autocorrelation `|P(slot[t] == slot[t-1]) - 0.5| < 0.01`,
   - Every `(prev_slot, prev_lang)` conditional probability `P(slot[t] == 0)`
     strictly within `[0.48, 0.52]`.
4. Exact 0-token per-slot length match (`control_ind_4096` == `bind_1tok_open_4096`
   bit-for-bit identical packed row lengths, supervised tokens, and Stage 1A
   placement).

## Evaluation ladder (CPU, BOS, no EOS, ties fail)

1. **Unseen stream sets (`32` four-way 1-tok sets + `32` four-way 2-tok sets,
   half EN / half ID):** same key/target pools, strictly excluded from the
   training stream (`forbidden` context pairs). Measure prompt accuracy,
   four-way accuracy, target NLL, and Phase-1 `P(v1) + P(v2)` + exact top-2.
2. **Double-zero-shot held-out 1-tok key × held-out target sets (`32` four-way
   sets, `16 EN + 16 ID`):** held-out 1-token keys (`cup, bowl, plate, pan` /
   `gelas, mangkuk, piring, wajan`) × held-out targets (`milk/water`,
   `bread/mango`, `broth/juice`, `egg/cake`) — **neither key nor target ever
   appeared in the stream!** Directly measures both token-agnostic identity
   copying (`P(v1) + P(v2)`) and zero-shot content-addressed binding (`4way`).
3. **`SPEC-IMM-R` `familiar` (`32` four-way sets) & `primary` (`104` four-way
   sets, incl. novel wording + bilingual cooking ingredient/duration binding),**
   plus `P(v1) + P(v2)` mass on `familiar_object` to compare directly against
   `SPEC-IMM-STREAM`'s `0.0005–0.0079` baseline.
4. **External regressions at step 4096:** `SPEC-IMM-S` (bilingual word order
   & non-numerical actor–object recall), `SPEC-IMM-Q` (copy, order,
   reference, retrieve, compare), Stage A fresh primary (`128` pairs, BOS).

## Predeclared decision rule (seed-0 screen)

- **Phase-2 induction emergence:** `>= 85%` (`>= 109/128`) prompt accuracy,
  `>= 70%` (`>= 23/32`) four-way accuracy, and `mean_target_nll < 0.35`
  (decisively below `ln(2) = 0.693`) on the arm's matched unseen stream sets
  (while `control_ind_4096` stays near `50%` / `0/32` four-way).
- **Token-agnostic identity copying:** `mean P(v1) + P(v2) >= 0.50` on
  completely held-out targets (`heldout_1tok` and/or `familiar_object`), vs
  `SPEC-IMM-STREAM`'s `0.0017` rank-24 baseline.
- **Multi-seed replication trigger (seeds 1, 2):** if either `bind` arm
  passes Phase-2 induction emergence AND achieves `>= 10/32` four-way on
  double-zero-shot `heldout_1tok` or `+15` held-out novel-wording two-entity
  pairs (`/208`, positive in both EN and ID) over `control_ind_4096`.

## Verification ladder

- **L1/L2 (`tests/spec_immersion_induction.py`):** verify disjoint open-vocab
  pools, zero duplicates in both `bind` and `control`, packed-row conditional
  unpredictability check (including synthetic failure test that catches
  `SPEC-IMM-STREAM`'s 6-scene cyclic pattern!), and 0-token matched packing.
- **L3 (preflight):** finite audit over all 32,768 packed rows per arm.
- **L0 (dev-only):** stored locally in `artifacts/immersion_induction/`
  (gitignored).
