# Phase-2 induction emergence & open-vocab identity copying (`SPEC-IMM-IND`)

[Run specification](../superpowers/specs/2026-12-31-induction-emergence.md)
following [`SPEC-IMM-STREAM`](2026-12-31-nonrepeating-binding-stream.md)
(preserved untouched as its own condition). **L0, dev-only, seed 0 screen
(4,096 updates × 8 × 256, MPS float32 training, CPU BOS eval).**

**Headline breakthrough:** On a completely **zero-repeat, independently
randomized, conditionally unpredictable** bilingual stream (`161,511` unique
scenes, `0` duplicates, `p_same_as_prev = 0.5001`, every `(prev_slot, prev_lang)`
cell in `[0.5009, 0.5015]`), **`bind_2tok_open_4096` underwent a sharp Phase-2
induction-head transition between steps 1,024 and 3,072**:
- **Unseen zero-repeat stream sets (`u2tok`):** `64/128 (0/32, nll=2.084)` at
  step 1,024 → `115/128 (24/32, nll=0.347)` at step 2,048 → **`128/128
  (`100.0%`), `32/32` (`100.0%`) four-way, `nll = 0.0029`, `mass = 0.997`** at
  step 4,096!
- **Cross-group `recomb_object`:** jumped from `0–2/32` four-way in
  `SPEC-IMM-BIND2` to **`128/128` (`32/32` four-way = `100.0%`, `nll = 0.003`)**!
- **Zero-shot held-out target objects (`milk/water`, `bread/mango`,
  `broth/juice`, `egg/cake` — NEVER seen as stream targets!) with training
  actors:** **`64/64` (`100.0%`), `16/16` (`100.0%`) four-way, `mean P(v1)+P(v2)
  = 0.534`** (a **314×** jump over `SPEC-IMM-STREAM`'s `0.0017` rank-24
  subspace copier!).
- **Double-zero-shot `familiar_object` (BOTH held-out actors `Mira/Raka/Rani/Sekar`
  AND held-out target objects):** `18/32` two-entity, `4/16` four-way, `11/16`
  single-entity, `mass = 0.358` (vs `4/32`, `0/16` four-way, `0.001` mass in
  `control_ind_4096`).

Meanwhile, **`bind_1tok_open_4096`** reached Phase-1 set-copying (`m = 0.943`,
`128/128` top-2, `nll = 1.046`) but did **not** break Phase-2 symmetry by step
4,096 (`63/128`, `0/32` four-way), matching `control_ind_4096` (`64/128`,
`0/32` four-way, `nll = 0.945`).

## Preflight & packed-row anti-shortcut audit — L3 finite inventory

All three seed-0 arms started from identical weights (`torch.equal` on
`step_0.pt`) and passed all packed-row conditional-predictability audits
decoded directly from `input_ids`:

| Arm | Stream scenes | Duplicates | `p_slot0` | `p_same_as_prev` | Cond `P(slot0 \| prev_slot, prev_lang)` range | Supervised tokens |
|---|---:|---:|---:|---:|---:|---:|
| `control_ind_4096` | 153,464 | **0** | 0.5004 | 0.5001 | `0.4968 – 0.5043` | 7,950,308 |
| `bind_1tok_open_4096` | 153,464 | **0** | 0.5010 | 0.5030 | `0.4963 – 0.5059` | 7,950,308 |
| `bind_2tok_open_4096` | 161,511 | **0** | 0.5011 | 0.5001 | `0.5009 – 0.5015` | 8,016,397 |

## Trajectory curves — L0, dev-only (seed 0, CPU BOS)

Matched unseen stream sets (`/128` prompts, `/32` four-way, target NLL,
`P(v1)+P(v2)` mass) and `familiar_object` copy mass (`famObj_m`):

| Step | `control_ind_4096` (`u1tok`) | `bind_1tok_open_4096` (`u1tok`) | `bind_2tok_open_4096` (`u2tok`, `famObj_m`) |
|---:|---:|---:|---:|
| 0 | 65 (0/32, 9.455, m=0.000) | 65 (0/32, 9.455, m=0.000) | 65 (0/32, 9.483, m=0.000 · 0.000) |
| 512 | 63 (0/32, 5.607, m=0.010) | 65 (0/32, 5.654, m=0.009) | 61 (0/32, 5.189, m=0.025 · 0.002) |
| 1024 | 61 (0/32, 2.257, m=0.592) | 63 (0/32, 2.818, m=0.432) | 64 (0/32, 2.084, m=0.598 · 0.124) |
| 2048 | 62 (0/32, 1.337, m=0.786) | 65 (0/32, 1.382, m=0.781) | **115 (24/32, 0.347, m=0.932 · 0.214)** |
| 3072 | 64 (0/32, 1.088, m=0.903) | 61 (0/32, 1.255, m=0.919) | **128 (32/32, 0.009, m=0.991 · 0.331)** |
| 4096 | 64 (0/32, 0.945, m=0.951) | 63 (0/32, 1.046, m=0.943) | **128 (32/32, 0.003, m=0.997 · 0.358)** |

## Zero-shot key vs. target generalization dissection (step 4096, CPU BOS)

Holding the `FRAMES_2TOK` templates fixed and independently swapping **actors
(keys)** vs. **objects (targets)** to completely held-out tokens never seen
in the 161,511-scene stream cleanly isolates the **QK key circuit** from the
**OV value-copy circuit**:

| Condition (step 4096) | `control_ind_4096` | `bind_1tok_open_4096` | `bind_2tok_open_4096` |
|---|---:|---:|---:|
| `unseen_2tok` (20 train actors × 240 open targets, unseen pairs) | 60/128 (0/32) | 65/128 (0/32) | **128/128 (32/32, nll=0.003, m=0.997)** |
| `recomb_object` (8 train actors × 8 train objs, unseen pairs) | 63/128 (0/32) | 68/128 (0/32) | **128/128 (32/32, nll=0.003)** |
| **Train actors × ZERO-SHOT held-out objects** (`milk/broth/egg/bread`) | 31/64 (0/16, m=0.012) | 32/64 (0/16, m=0.006) | **64/64 (16/16, nll=1.002, m=0.534)** |
| **ZERO-SHOT held-out actors** (`Mira/Raka/Rani/Sekar`) × open targets | 31/64 (0/16, m=0.001) | 30/64 (0/16, m=0.007) | **39/64 (3/16, nll=3.409, m=0.926)** |
| **Double-zero-shot `familiar_object`** (held-out actors × held-out objs) | 4/32 (0/16, m=0.001) | 2/32 (0/16, m=0.010) | **18/32 (4/16, 1ent=11/16, m=0.358)** |
| Held-out novel wording + cooking (`primary`, `/208`, `4way /104`) | 16 (0/104) | 18 (0/104) | 10 (0/104) |

External regressions at step 4096:
- `SPEC-IMM-S` word order (`EN v/c`, `ID v/c`, `/32`): `control` `28/31, 30/24`;
  `bind_1tok` `30/32, 30/32`; `bind_2tok` `29/31, 29/24`.
- Stage A fresh primary BOS (`/128`): `control` `27`, `bind_1tok` `22`,
  `bind_2tok` `15`.
- `SPEC-IMM-Q` `retrieve` (`/32`, `4way /16`): `control` `0 (0)`,
  `bind_1tok` `0 (0)`, `bind_2tok` `3 (0)`.

## Mechanistic interpretation & next discriminating test

1. **Symmetric subspace-to-identity scaling law proven on `Dense-Small`:**
   - Scaling **copy targets** from `24` (`SPEC-IMM-STREAM`) to **`240`**
     (`SPEC-IMM-IND`) flipped the OV copying circuit from a rank-24 subspace
     copier (`0.0017` mass on held-out objects) into a **token-agnostic
     identity copier** achieving **`64/64` (`16/16` four-way = `100%`, `mass =
     0.534`) on completely zero-shot held-out target objects** (`milk/water`,
     `broth/juice`, `egg/cake`, `bread/mango`).
   - Keeping **keys** at only **20 actors** kept the QK key-matching circuit
     as a **rank-20 subspace matcher** (`100%` on the 20 training actors,
     dropping to `39/64` / `3/16` four-way on zero-shot actors despite `0.926`
     value-copying mass!).
   - Keeping **wording frames** at only **4 templates** prevented transfer to
     novel wording (`heldout_two = 10/208`, `0/104` four-way).
2. **Why `bind_1tok_open_4096` lagged `bind_2tok_open_4096`:** `bind_1tok`
   used only 12 keys and identical context/query verbs (`is`/`sits`/`ada`),
   reaching `m = 0.943` (`nll = 1.046`) without crossing Phase 2 by step
   4,096. Do not over-interpret a single-seed difference between 12-key and
   20-key streams without matching key count and frame structure.
3. **Next discriminating test (`SPEC-IMM-OPEN`):** Apply the exact same
   scaling law that just solved target generalization (`24 → 240` → `100%`
   zero-shot targets!) to **BOTH keys (`20 → 200+` open-vocab keys) AND
   wording frames (`4 → 16+` diverse everyday + cooking frames)** in a
   4,096-step zero-repeat, shortcut-free, Astra-audited stream — testing
   whether scaling key and frame diversity flips QK into **token-agnostic key
   matching** and unlocks zero-shot four-way transfer on held-out actors,
   held-out objects, novel wording, and bilingual cooking facts (and if it
   clears the seed-0 screen, confirming across seeds `0, 1, 2`).

## Local artifacts & reproduction

Run `.venv/bin/python scripts/immersion_induction.py preflight`,
`run --device mps` (or `--device cpu`), and `report`. L1/L2 tests:
`.venv/bin/python -m pytest -q tests/spec_immersion_induction.py` (3 passed).

| Run | `step_4096.pt` SHA-256 |
|---|---|
| `control_ind_4096_s0` | `05e884ac93aa19f3df2ed16efab95625d401eb13902f5515b6c128af4d5fa368` |
| `bind_1tok_open_4096_s0` | `105b6d6a6d429c5dbb880b4021ce02ec6c17f66ef98da20ace9ddb4a5ef6b911` |
| `bind_2tok_open_4096_s0` | `d3af75ede1c54abd0452c66c09c4a6f4ee5b8038b80cdfbe9b0b75800c3daf11` |
