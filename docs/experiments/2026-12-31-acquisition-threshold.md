# Reversible-binding acquisition threshold diagnostic (`SPEC-IMM-ACQ`)

[Run specification](../superpowers/specs/2026-12-31-acquisition-threshold.md)
following [`SPEC-IMM-R`](2026-12-31-restatement-binding.md). **L0, dev-only,
seed 0 screen (2,048 updates × 8 × 256, MPS float32 training, CPU BOS eval).**

**Headline finding:** Extending training from 512 to 2,048 steps drove **all
four arms** (`control_2048`, `bind_2048`, `bind_active_vocab_2048`,
`bind_dense_2048`) to **`144/144` (`100%`, `72/72` reversible pairs,
`nll = 0.002–0.016`)** on the two-entity training slots — yet **none**
triggered held-out two-entity transfer (`25–28/208` vs `28/208` control;
`0/104` four-way sets in every arm). A direct **sentence-order swap test**
(`S1. S2. Q` → `S2. S1. Q`) caught the exact cause: **every arm exploited a
Clever-Hans mention-order shortcut** (`144/144 → 13–24/144`, `83–91%`
backwards!). Because each training pair always placed entity A in sentence 1
and entity B in sentence 2, `Dense-Small` learned an almost-perfect
**positional slot-copying circuit + static actor-to-slot table** rather than
content-addressed entity matching.

## Trajectory curves — L0, dev-only (seed 0, CPU BOS)

Identical seed-0 initialization verified across all four arms (`torch.equal`
on `step_0.pt`). `control_2048`, `bind_2048`, and `bind_active_vocab_2048`
shared identical packed schedules (`3,946,152` supervised tokens, `21.95%`
intervention scene share); `bind_dense_2048` had `3,971,096` supervised tokens
(`52.95%` bind scene share). `bind_active_vocab_2048` verified `0.00000` max
abs drift across all `9,488` inactive tied-embedding rows (vs `0.428–0.448`
in the full-12k arms).

### 1. Training-slot acquisition (`train_2ent /144` & `pairs /72`; `train_1ent /144` & `pairs /72`)

| Step | `control_2048` `2ent` (`1ent`) | `bind_2048` `2ent` (`1ent`) | `bind_active_vocab_2048` `2ent` (`1ent`) | `bind_dense_2048` `2ent` (`1ent`) |
|---:|---:|---:|---:|---:|
| 0 | 74 (2/72) · 66 (1/72) | 74 (2/72) · 66 (1/72) | 74 (2/72) · 66 (1/72) | 74 (2/72) · 66 (1/72) |
| 256 | 73 (2/72) · 67 (0/72) | 72 (0/72) · 74 (2/72) | 72 (2/72) · 81 (11/72) | 72 (0/72) · 72 (0/72) |
| 512 | 74 (5/72) · 66 (3/72) | 77 (7/72) · 113 (41/72) | 74 (6/72) · 115 (43/72) | 85 (20/72) · 133 (61/72) |
| 1024 | 121 (49/72) · 74 (29/72) | 134 (62/72) · 144 (72/72) | 113 (42/72) · 143 (71/72) | **144 (72/72)** · **144 (72/72)** |
| 1536 | **144 (72/72)** · 72 (36/72) | **144 (72/72)** · **144 (72/72)** | **144 (72/72)** · **144 (72/72)** | **144 (72/72)** · **144 (72/72)** |
| 2048 | **144 (72/72)** · 72 (36/72) | **144 (72/72)** · **144 (72/72)** | **144 (72/72)** · **144 (72/72)** | **144 (72/72)** · **144 (72/72)** |

### 2. Held-out novel-wording transfer & familiar templates (`heldout_two /208`, `heldout_1 /104`, `fam_two /64`, `fam_1 /32`)

| Step | `control_2048` (`h2 / h1 / f2 / f1`) | `bind_2048` (`h2 / h1 / f2 / f1`) | `bind_active_vocab_2048` (`h2 / h1 / f2 / f1`) | `bind_dense_2048` (`h2 / h1 / f2 / f1`) |
|---:|---:|---:|---:|---:|
| 0 | 0 / 0 / 1 / 2 | 0 / 0 / 1 / 2 | 0 / 0 / 1 / 2 | 0 / 0 / 1 / 2 |
| 256 | 0 / 5 / 0 / 0 | 7 / 4 / 1 / 0 | 3 / 1 / 1 / 2 | 0 / 2 / 1 / 1 |
| 512 | 11 / 7 / 1 / 3 | 18 / 16 / 6 / 9 | 16 / 15 / 8 / 11 | 21 / 24 / 9 / 16 |
| 1024 | 28 / 20 / 12 / 7 | 30 / 30 / 15 / 17 | 24 / 22 / 10 / 16 | 25 / 23 / 16 / 19 |
| 1536 | 25 / 15 / 15 / 11 | 23 / 21 / 19 / 19 | 27 / 22 / 9 / 15 | 28 / 27 / 10 / 19 |
| 2048 | 28 / 22 / 16 / 10 | 25 / 24 / 15 / 21 | 27 / 22 / 10 / 15 | 28 / 28 / 12 / 20 |

All four arms scored **`0/104` four-way sets** on held-out novel wording at
every checkpoint (and `0/32` four-way on familiar templates at step 2048).
On **single-entity familiar templates** (`fam_1 /32`), `bind_2048` (`21/32`)
and `bind_dense_2048` (`20/32`) doubled `control_2048` (`10/32`), showing
genuine single-entity copying on familiar frames with held-out entities.

## Clever-Hans shortcut falsification (post-hoc CPU check, step 2048)

Why did `control_2048` also reach `144/144` (`72/72` pairs) on `bind`'s
two-entity training prompts? In `SPEC-IMM-R`'s `two_specs`, each training
pair always placed entity 0 in sentence 1 and entity 1 in sentence 2 (and
`control` mapped its disjoint group-B entity 0 to position 1 and entity 1 to
position 2). Swapping only the order of the two context sentences (`S1. S2. Q`
→ `S2. S1. Q`, keeping every entity–value fact identical) directly separates
true entity-identity binding from positional slot-copying:

| Arm (step 2048, CPU BOS) | Original `S1. S2. Q` (`/144`, pairs `/72`) | Swapped `S2. S1. Q` (`/144`, pairs `/72`) | Swapped mean target NLL |
|---|---:|---:|---:|
| `control_2048` | 144 (72/72) | **20 (3/72)** | 4.000 |
| `bind_2048` | 144 (72/72) | **21 (7/72)** | 4.550 |
| `bind_active_vocab_2048` | 144 (72/72) | **24 (8/72)** | 4.587 |
| `bind_dense_2048` | 144 (72/72) | **13 (2/72)** | 5.514 |

Swapping `S1 ↔ S2` inverted accuracy from `100%` to `9–17%` (`83–91%`
backwards, NLL jumping from `0.002–0.016` to `4.00–5.51`). That proves two
things simultaneously:
1. **`Dense-Small` *did* build a sharp, high-accuracy in-context copying
   circuit** between steps 512 and 1,536 (copying arbitrary reversible objects
   and numbers from slot 1 or slot 2 to `nll = 0.002`).
2. **It never needed to build content-addressed entity matching**, because a
   100%-reliable static `entity → slot_position` shortcut existed in the
   training set — so gradient descent took the shortcut, leaving held-out
   actors/vessels (`four: 0/104`) unsolved.

## Step 2048 external regressions & active-vocab notes — L0, dev-only

| Arm | `SPEC-IMM-S` order (`EN v/c`, `ID v/c`, `/32`) | Stage A fresh primary (`/128`) | `SPEC-IMM-Q` `copy` (`/40`) | `SPEC-IMM-Q` `retrieve` (`/32`) | Inactive emb max drift |
|---|---:|---:|---:|---:|---:|
| `control_2048` | 32/32, 27/28 | 12 | 3 | 1 | 0.43419 |
| `bind_2048` | 31/31, 31/28 | 17 | 0 | 1 | 0.42761 |
| `bind_active_vocab_2048` | 26/31, 31/25 | 24 | 11 | 5 | **0.00000** |
| `bind_dense_2048` | 32/32, 31/28 | 26 | 4 | 3 | 0.44833 |

Secondary observations (single seed, do not overclaim):
- Masking inactive logits (`bind_active_vocab_2048`) eliminated inactive
  embedding drift (`0.00000`) without changing the slot-copying acquisition
  curve (`144/144` by step 1536), ruling out unused-vocab softmax drag as the
  blocker to copying acquisition. Notably, it scored higher than `bind_2048`
  on Stage A fresh primary (`24` vs `17`), `SPEC-IMM-Q` `copy` (`11/40` vs
  `0/40`), and `retrieve` (`5/32` vs `1/32`), warranting multi-seed checking
  once the mention-order shortcut is closed.
- Neither `bind_2048`, `bind_active_vocab_2048`, nor `bind_dense_2048`
  triggered multi-seed replication (`delta_vs_control` = `-3, -1, 0`).

## Next discriminating test

**Close the Clever-Hans mention-order shortcut:** balance both entity orders
(`(e1, e2)` and `(e2, e1)` equally) and cross entities across pairs in `bind`
so every training entity appears 50% in sentence 1 and 50% in sentence 2 —
and ensure `control` also has zero entity-to-position correlation. Then re-run
the 2,048-step acquisition & transfer test (plus `S1 ↔ S2` invariance and
held-out four-way transfer across objects, amounts, and cooking facts). If
`Dense-Small` crosses `>85%` on order-balanced reversible two-entity training
passages, it **must** form a genuine content-addressed entity-matching circuit.

## Local artifacts & reproduction

Run `.venv/bin/python scripts/immersion_acquisition.py preflight`,
`run --device mps` (or `--device cpu`), and `report`. L1/L2 tests:
`.venv/bin/python -m pytest -q tests/spec_immersion_acquisition.py` (4 passed).

| Run | `step_2048.pt` SHA-256 |
|---|---|
| `control_2048_s0` | `4c9b8ebf22469df44810fc9895bd306d04d7547bf788e5d20db14a4f6899ae7e` |
| `bind_2048_s0` | `ec934eb4cb572fc9c833306d85a96c20d0687575229a8f7063e1ea87be86333d` |
| `bind_active_vocab_2048_s0` | `bb15aab69dd344c244504b2bc0db61fc3ec6e4831f3f6e92c22dcdc12d24f1f9` |
| `bind_dense_2048_s0` | `60a506b017982f9acb09599883190a01526ba1a7dac2812f22b8947083aae785` |
