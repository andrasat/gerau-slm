# Zero-repeat combinatorial bilingual binding stream (`SPEC-IMM-STREAM`)

[Run specification](../superpowers/specs/2026-12-31-nonrepeating-binding-stream.md)
following [`SPEC-IMM-BIND2`](2026-12-31-balanced-binding.md). **L0, dev-only,
seed 0 screen (2,048 updates × 8 × 256, MPS float32 training, CPU BOS eval).**

**Headline finding:** Training on **`75,269` unique, zero-repeat** balanced
two-entity binding scenes (50/50 with the 1,024 Stage 1A narratives) exposed
two sharp mechanistic phenomena:

1. **Phase 1 (In-Context Set-Copying) emerged to `100.0%` (`128/128` exact
   top-2) on completely unseen combinations — but remained scoped to the
   24 training target tokens.** On completely unseen stream sets, all three
   arms drove target NLL from `9.45` down to `0.815–0.833` (just above
   `ln(2) = 0.693`) and placed **`93.0%–98.3%` of total 12,000-token softmax
   mass** on the exact two context values `{v1, v2}` (`128/128` exact top-2
   on both `stream_object` and `stream_amount`). Yet on `familiar_object`
   (same training frames, **held-out** object tokens `milk/water`,
   `broth/juice`, `egg/cake`, `bread/mango`), `{v1, v2}` received only
   **`0.05%–0.79%` probability mass** (`0/64` top-2) — proving a 24-token
   target pool produces a **subspace copier**, not a token-agnostic identity
   copying circuit (`W_OV ≈ I`).
2. **Phase 2 (Entity-Key Symmetry Breaking below `ln(2)`) did NOT yet fire
   by step 2,048.** Accuracy on unseen stream sets stayed at chance
   (`132/256 = 51.6%` `bind_stream_2048`, `126/256` `bind_stream_active_2048`,
   `130/256` `control_stream_2048`; **`0/64` four-way** in all three arms).
   All three arms only reached the `ln(2)` set-copying plateau (`nll ≈ 0.82`)
   at step 1,536–2,048, right as cosine LR decayed to `1e-4`.

## Preflight & stream audit — L3 finite inventory

All three seed-0 arms started from identical weights (`torch.equal` on
`step_0.pt`) and shared bit-for-bit identical 16,384-row packed schedules
(`3,958,618` supervised tokens, `235,686` padding tokens):
- **`75,269` packed stream scenes** + **`75,270` Stage 1A background scenes**
  (`50.00%` stream share).
- **`zero_stream_repeats: true`** (`75,270` unique texts generated without
  replacement; `25,090` EN obj, `25,090` ID obj, `12,545` EN amt, `12,545`
  ID amt; strictly disjoint from all 64 held-out stream sets and 64
  recombined sets).
- Exact 0-token per-slot length match (`bind == control`), exact 50/50
  `bind` slot balance (`37,638` vs `37,632`), independent ~50/50 `control`
  slot rate (`37,862` vs `37,408`), zero contradictions.
- **Post-hoc L3 caveat (preserved as separate experimental condition):** an
  independent packed-row audit (`scripts/stream_order_check.py`) found that
  because `stream_counter` cycled deterministically in blocks of 6 scenes
  (`target_slot = (stream_counter // 6) % 2`), `58,885/58,885` (`100%`) of
  non-first stream scenes in `bind` had their `target_slot` predictable from
  the previous stream scene's `(slot, is_id_amount)` (vs `29,279/58,885 = 49.7%`
  in `control`), and `control` had `319` duplicate texts (uniqueness was only
  asserted on `bind`). A direct 2-scene prepend check on the saved step-2048
  checkpoints showed `bind_stream_2048` did **not** exploit cross-scene slot
  copying (`32/64` after slot-0 vs `32/64` after slot-1; `bind_stream_active_2048`:
  `37/64` vs `30/64`), and Phase-1 set-copying occurred identically in
  `control_stream_2048`. This run is preserved untouched as its own condition;
  subsequent stream specs randomize `target_slot`, `lang`, and `kind`
  independently and assert conditional unpredictability on packed rows in L3.
- Active vocab: `2,512` active IDs (`bind_stream_active_2048` verified
  `0.00000` max abs drift across all `9,488` inactive tied-embedding rows).

## Trajectory curves — L0, dev-only (seed 0, CPU BOS)

### 1. Unseen zero-repeat stream sets (`prompts /256`, `4way /64`, `mean target NLL`)

| Step | `control_stream_2048` | `bind_stream_2048` | `bind_stream_active_2048` |
|---:|---:|---:|---:|
| 0 | 128 (0/64, nll=9.447) | 128 (0/64, nll=9.447) | 128 (0/64, nll=9.447) |
| 256 | 129 (0/64, nll=2.440) | 131 (0/64, nll=2.438) | 128 (0/64, nll=2.519) |
| 512 | 127 (0/64, nll=2.183) | 129 (0/64, nll=2.130) | 128 (0/64, nll=2.194) |
| 1024 | 127 (0/64, nll=1.425) | 128 (0/64, nll=1.394) | 127 (0/64, nll=1.242) |
| 1536 | 124 (0/64, nll=0.952) | 125 (0/64, nll=0.936) | 132 (0/64, nll=0.942) |
| 2048 | 130 (0/64, nll=0.815) | 132 (0/64, nll=0.833) | 126 (0/64, nll=0.828) |

### 2. Step-2048 Phase-1 Set-Copying diagnostic (`mean P(v1)+P(v2)` out of 12,000 tokens; `exact top-2`)

| Bank | `control_stream_2048` | `bind_stream_2048` | `bind_stream_active_2048` |
|---|---:|---:|---:|
| **Unseen stream `stream_object`** (`/128`) | `0.9383` (**128/128**) | `0.9294` (**128/128**) | `0.9393` (**128/128**) |
| **Unseen stream `stream_amount`** (`/128`) | `0.9824` (**128/128**) | `0.9807` (**128/128**) | `0.9831` (**128/128**) |
| Held-out `familiar_amount` (`/64`) | `0.5922` (26/64) | `0.4808` (22/64) | `0.2864` (15/64) |
| Held-out `transfer_amount_seen_pairs` (`/80`) | `0.4573` (43/80) | `0.3493` (26/80) | `0.5609` (34/80) |
| Held-out `transfer_amount_novel_pairs` (`/80`) | `0.1769` (1/80) | `0.1314` (0/80) | `0.0908` (0/80) |
| Held-out `familiar_object` (`/64`) | **`0.0005` (0/64)** | **`0.0017` (0/64)** | **`0.0079` (0/64)** |
| Held-out `transfer_object` (`/128`) | `0.0005` (0/128) | `0.0029` (0/128) | `0.0037` (0/128) |
| Held-out `transfer_cooking_ing` (`/64`) | `0.0016` (0/64) | `0.0003` (0/64) | `0.0006` (0/64) |
| Held-out `transfer_cooking_dur` (`/64`) | `0.0307` (1/64) | `0.0009` (0/64) | `0.0278` (1/64) |

Notice the stark split between `transfer_amount_seen_pairs` (`0.35–0.56`,
`26–43/80` exact top-2) and `transfer_amount_novel_pairs` (`0.09–0.18`,
`0–1/80` top-2), and the near-zero mass on `familiar_object` (`0.0005–0.0079`)
versus `0.93–0.94` on `stream_object`.

### 3. Step-2048 generalization & external regressions (`L0`, seed 0, CPU BOS)

| Measure | `control_stream_2048` | `bind_stream_2048` | `bind_stream_active_2048` |
|---|---:|---:|---:|
| `recomb` (`/256`, `4way /64`) | 127 (0/64) | 132 (0/64) | 124 (0/64) |
| `familiar` (`2ent /64`, `4way /32`, `1ent /32`) | 5 / 0 / 10 | 3 / 0 / 13 | 5 / 0 / 13 |
| `heldout` (`2ent /208`, `4way /104`, `1ent /104`) | 17 / 0 / 25 | 18 / 0 / 26 | 25 / 0 / 23 |
| `SPEC-IMM-S` EN order (`verb` / `color`, `/32`) | 31 / 32 | 32 / 31 | 30 / 32 |
| `SPEC-IMM-S` ID order (`verb` / `color`, `/32`) | 30 / 30 | 27 / 29 | 28 / 30 |
| Stage A fresh primary BOS (`/128`) | 26 | 26 | 20 |
| `SPEC-IMM-Q` `copy` (`/40`) / `retrieve` (`/32`, `4way /16`) | 7 / 5 (0) | 10 / 4 (0) | 11 / 4 (0) |
| Inactive embedding max abs drift | 0.47611 | 0.44262 | **0.00000** |

## Implication & next discriminating test

1. **Both phases of induction-head emergence are now cleanly localized:**
   - **Phase 1 (set-copying)** emerged to `100%` (`128/128` top-2) by step
     1,536–2,048 on unseen zero-repeat cards, but remained confined to the 24
     training target tokens.
   - **Phase 2 (entity-key symmetry breaking below `ln(2) = 0.693`)** never
     received sufficient post-plateau optimization: the model only reached
     `nll ≈ 0.82` right as cosine LR hit its floor at step 2,048, while using
     **2-token entity keys** (`Anisa`, `red jar`) and only ~2.8% target-token
     gradient density.
2. **Next discriminating test (`SPEC-IMM-IND`, pure induction-head probe on
   `Dense-Small`):** test directly whether `Dense-Small` breaks the `ln(2)`
   symmetry barrier into true content-addressed key–value binding when we
   separate the two remaining factors:
   - **(a) Post-plateau horizon & non-decaying LR** (continue or run 4,096–6,144
     steps past the `ln(2)` plateau, starting from a single-token key vs
     2-token key contrast so we know whether multi-token entity composition or
     step count is blocking Phase 2), and
   - **(b) Open-vocabulary target copying** (sample copy targets across
     hundreds of seen BPE tokens rather than 24 fixed nouns) to test when the
     OV circuit switches from a rank-24 subspace copier to a token-agnostic
     identity copier (`W_OV ≈ I`).

## Local artifacts & reproduction

Run `.venv/bin/python scripts/immersion_stream_binding.py preflight`,
`run --device mps` (or `--device cpu`), and `report`. L1/L2 tests:
`.venv/bin/python -m pytest -q tests/spec_immersion_stream_binding.py`
(3 passed).

| Run | `step_2048.pt` SHA-256 |
|---|---|
| `control_stream_2048_s0` | `c66816e61a4720da4210fbe1e010916dae8bdbd60923f9d7e220579610e382dc` |
| `bind_stream_2048_s0` | `c15a8d22c71b7e9e47c59dcad975dfc895ca0fb7a2a37db163755d2a9b4dfb26` |
| `bind_stream_active_2048_s0` | `d60b78fb03ee0d3275adc8b7212bb753cf101502b41bcc7f03141385e60db734` |
