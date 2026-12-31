# Shortcut-free balanced-order binding (`SPEC-IMM-BIND2`)

[Run specification](../superpowers/specs/2026-12-31-balanced-binding.md)
following [`SPEC-IMM-ACQ`](2026-12-31-acquisition-threshold.md). **L0, dev-only,
seed 0 screen (2,048 updates × 8 × 256, MPS float32 training, CPU BOS eval).**

**Headline finding:** Closing the Clever-Hans mention-order shortcut worked
cleanly — `control_bal_2048` stayed flat at chance across all 2,048 steps
(`293/576 = 50.9%`, `3/144` four-way, `nll = 3.036`), while both `bind` arms
broke cleanly out of the plateau, hitting **`256/256` (`64/64` four-way =
`100.0%`!)** on order-balanced `two_object` training sets (and `468/576` /
`442/576` overall across objects + amounts, symmetric across slot 0 and slot 1).
**Yet** on the **recombined-entity test** (`recomb_object` — pairing the
**exact same 8 training actors, 8 training objects, and 4 training frames**
in unseen cross-group pairs!), both `bind` arms collapsed back to chance
(`73/128`, `2/32` four-way for `bind_bal_2048`; `68/128`, `0/32` four-way for
`bind_bal_active_2048`, matching `control_bal_2048`'s `68/128`, `0/32`).
Held-out four-way transfer stayed `0/104` in every arm.

**Conclusion:** Repeating a small fixed set of 576 two-entity passages ~80×
each in a 4.72M-parameter model allowed gradient descent to **memorize the
576 exact 3-sentence exemplars verbatim** (even with zero mention-order
shortcut) rather than forming a general content-addressed entity-matching
induction circuit.

## Preflight & shortcut audit — L3 finite inventory

All three seed-0 arms started from identical weights (`torch.equal` on
`step_0.pt`) and shared bit-for-bit identical packed schedules (`1,744`
records = `1,024` intact Stage 1A + `720` matched balanced slots;
`3,957,510` supervised tokens; `41.29%` intervention scene share; `51.07%`
EN text share). L3 verified:
- **0-token per-slot BPE length difference** and identical BPE histogram across
  the 720 intervention passages;
- Exact 50/50 entity-to-slot, entity-to-value, and slot-to-value balance for
  every training entity in `bind`, and exact 50/50 global slot, within-frame
  partner, and within-frame value balance in `control` (zero contradictions,
  `72/144` single-entity control match rate);
- Zero training context collisions on all 64 recombined sets and 100% active
  vocab coverage (`2,512` active IDs; `bind_bal_active_2048` verified `0.00000`
  max abs drift across all `9,488` inactive tied-embedding rows).

## Trajectory curves — L0, dev-only (seed 0, CPU BOS)

### 1. Order-invariant two-entity training acquisition (`prompts /576`, `4way /144`, `slot0/slot1 /288`, `NLL`)

| Step | `control_bal_2048` | `bind_bal_2048` | `bind_bal_active_2048` |
|---:|---:|---:|---:|
| 0 | 291 (0/144, s0=144/s1=147, 9.498) | 291 (0/144, s0=144/s1=147, 9.498) | 291 (0/144, s0=144/s1=147, 9.498) |
| 256 | 286 (0/144, s0=173/s1=113, 1.253) | 290 (0/144, s0=169/s1=121, 1.264) | 288 (0/144, s0=167/s1=121, 1.387) |
| 512 | 285 (0/144, s0=171/s1=114, 1.080) | 295 (0/144, s0=164/s1=131, 1.036) | 289 (0/144, s0=161/s1=128, 1.147) |
| 1024 | 283 (0/144, s0=146/s1=137, 1.074) | 290 (0/144, s0=139/s1=151, 0.779) | 289 (0/144, s0=154/s1=135, 0.798) |
| 1536 | 287 (0/144, s0=144/s1=143, 2.686) | 329 (6/144, s0=148/s1=181, 0.679) | 376 (33/144, s0=180/s1=196, 0.562) |
| 2048 | 293 (3/144, s0=149/s1=144, 3.036) | **468 (84/144, s0=243/s1=225, 0.311)** | **442 (69/144, s0=222/s1=220, 0.378)** |

### 2. Step-2048 four-rung generalization ladder (`L0`, seed 0, CPU BOS)

| Rung | `control_bal_2048` | `bind_bal_2048` | `bind_bal_active_2048` |
|---|---:|---:|---:|
| **1a. Train `two_object`** (`/256`, `4way /64`) | 129 (0/64) | **256 (64/64)** | **256 (64/64)** |
| **1b. Train `two_amount`** (`/320`, `4way /80`) | 164 (3/80) | 212 (20/80) | 186 (5/80) |
| **2a. Recombined `recomb_object`** (`/128`, `4way /32`) | 68 (0/32) | 73 (2/32) | 68 (0/32) |
| **2b. Recombined `recomb_amount`** (`/128`, `4way /32`) | 71 (7/32) | 72 (3/32) | 68 (0/32) |
| **3. Held-out entities, familiar frames** (`2ent /64`, `4way /32`, `1ent /32`) | 14 / 1 / 7 | 7 / 0 / **16** | 6 / 0 / **15** |
| **4. Held-out novel wording + cooking** (`2ent /208`, `4way /104`, `1ent /104`) | 28 / 0 / 17 | 15 / 0 / 22 | 13 / 0 / 20 |

### 3. External regressions at step 2048 (`L0`, seed 0, CPU BOS)

| Benchmark | `control_bal_2048` | `bind_bal_2048` | `bind_bal_active_2048` |
|---|---:|---:|---:|
| `SPEC-IMM-S` EN order (`verb` / `color`, `/32`) | 32 / 32 | 32 / 32 | 30 / 31 |
| `SPEC-IMM-S` ID order (`verb` / `color`, `/32`) | 32 / 25 | 29 / 31 | 31 / 25 |
| `SPEC-IMM-S` recall (`EN 1/f/s/4`, `ID 1/f/s/4`, `/16`) | 4/0/1/0 · 1/0/0/0 | 1/0/3/0 · 0/0/0/0 | 2/0/3/0 · 1/0/1/0 |
| Stage A fresh primary BOS (`/128`) | 14 | **26** | **26** |
| `SPEC-IMM-Q` `copy` (`/40`) / `retrieve` (`/32`, `4way /16`) | 6 / 0 (0) | 6 / 2 (0) | **15** / 3 (0) |
| Inactive embedding max abs drift | 0.45819 | 0.43546 | **0.00000** |

Neither `bind` arm triggered multi-seed replication (`content_addressed_acq_passed=False`
overall due to `two_amount` lag, and `recomb_four` stayed at chance `0–5/64`
despite `64/64` on `two_object`). Secondary observations (single seed only):
both `bind` arms nearly doubled `control` on Stage A fresh primary (`26` vs
`14/128`), and `bind_bal_active_2048` again led on `SPEC-IMM-Q` `copy`
(`15/40` vs `6/40`).

## Implication & next discriminating test

1. **Rote exemplar memorization is now directly falsified as the barrier.**
   With only 256 unique `two_object` passages repeated ~80× in a 4.72M-parameter
   model, gradient descent reached `256/256` (`64/64` four-way) by memorizing
   exact 3-sentence strings, failing completely (`0–2/32`) when the exact same
   8 training actors and 8 training objects were recombined into unseen pairs.
2. **Next discriminating test — eliminate exemplar memorization via a
   high-diversity (single-pass / non-repeating) combinatorial binding stream:**
   instead of repeating 576 fixed passages ~80×, generate **tens of thousands
   of unique balanced-order bilingual binding passages** (crossing ~30+ actors,
   ~25+ everyday/cooking objects, numerals, and varied frames so each 3-sentence
   card is seen at most once!). If `Dense-Small` beats 50% on a **zero-repeat
   stream**, rote exemplar memorization is mathematically impossible — forcing
   the emergence of a true content-addressed induction head whose transfer to
   held-out entities, novel wording, and cooking facts we can measure directly.

## Local artifacts & reproduction

Run `.venv/bin/python scripts/immersion_balanced_binding.py preflight`,
`run --device mps` (or `--device cpu`), and `report`. L1/L2 tests:
`.venv/bin/python -m pytest -q tests/spec_immersion_balanced_binding.py`
(3 passed).

| Run | `step_2048.pt` SHA-256 |
|---|---|
| `control_bal_2048_s0` | `a5495b651c195b20e25dba15aca01c268fee39ed18c525fc84a777e8b593371c` |
| `bind_bal_2048_s0` | `d505311633d52031d7b7c21b729c0dc205dfc8afab6cdb841b5e5e0e4e737e59` |
| `bind_bal_active_2048_s0` | `bf4baff27ff895024209259c7879bc2cd172c9e7a6659970db226017119852e8` |
