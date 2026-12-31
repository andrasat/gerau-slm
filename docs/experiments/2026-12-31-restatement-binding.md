# Matched restatement and entity-binding control (`SPEC-IMM-R`)

[Run specification](../superpowers/specs/2026-12-31-restatement-binding.md)
following the [word-order vs recall diagnostic](2026-12-31-order-and-recall.md).
**Decision: screen failed (`transferable_binding_screen_passed=False`).**
Adding 288 matched restatement and two-entity binding passages (~22% of a
1,312-passage corpus) at 512 updates did **not** produce transferable
two-entity binding (`control 18/624` vs `bind 16/624`; seed deltas `+3, -4, -1`;
`0/312` four-way sets in both arms). Post-hoc inspection of the training slots
revealed the direct cause: at 512 updates, `bind` had **not yet acquired
two-entity binding even on its own exact training passages** (`52.1%`
`two_object`, `52.9%` `two_amount`), while only partially acquiring
single-entity restatement (`69.3%` `single_object`, `67.9%` `single_amount`).

## Preflight and matching — L3 finite inventory

All six fresh `Dense-Small` fits started from paired initial weights on
seeds `0, 1, 2` (verified via `torch.equal` on `step_0.pt`), 512 updates ×
8 × 256 positions, standard packed attention, MPS float32 training, CPU
evaluation at step 512 with BOS (no EOS, zero ties).

- Shared background: all 1,024 intact Stage 1A passages (`pilot_lock.json`).
- Intervention: 288 matched slots (`144 EN + 144 ID`: 64 object + 80 amount
  per language).
- Exact matching verified (L3): **0-token per-slot BPE length difference**,
  **identical sentence multisets and per-round BPE token histograms**, zero
  contradictions in `control`, exact `72/144` single-entity match rate and
  `72/72` position balance in `control`, disjoint train/transfer actors,
  objects, vessels, colors, and complementary 5-cycle number pairs
  (`{(2,3),(3,4),(4,5),(5,6),(6,2)}` vs `{(2,4),(4,6),(6,3),(3,5),(5,2)}`).
- Eval coverage verified (L3): all 136 eval sets (`104` primary held-out
  transfer + `32` familiar-template sanity check) had **zero unseen words**,
  **zero unseen BPE IDs**, **zero training-sentence collisions**, and
  single-token lossless boundaries.
- Identical packed budgets per seed (`control == bind`):
  - Seed 0: `986,918` supervised / `61,658` padding / `33,310` scenes / `51.22%` EN
  - Seed 1: `986,296` supervised / `62,280` padding / `33,292` scenes / `51.18%` EN
  - Seed 2: `986,483` supervised / `62,093` padding / `33,299` scenes / `51.21%` EN

## Primary & familiar-template results — L0, dev-only

Per-seed endpoint scores (step 512, CPU, BOS; zero ties across all prompts):

| Seed & arm | Mean loss (final) | Primary two-entity `/208` (EN + ID) | Primary single `/104` | Primary four-way `/104` | Primary two-const `/104` | Familiar two `/64` | Familiar single `/32` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s0 control` | 2.1167 (0.4222) | 7 (6 + 1) | 0 | 0 | 86 | 2 | 0 |
| `s0 bind` | 2.1431 (0.4329) | 10 (6 + 4) | 18 | 0 | 78 | 5 | 10 |
| `s1 control` | 2.1475 (0.4529) | 7 (6 + 1) | 4 | 0 | 83 | 6 | 2 |
| `s1 bind` | 2.1387 (0.4352) | 3 (2 + 1) | 2 | 0 | 86 | 3 | 2 |
| `s2 control` | 2.1549 (0.4742) | 4 (3 + 1) | 5 | 0 | 90 | 0 | 2 |
| `s2 bind` | 2.1569 (0.4764) | 3 (3 + 0) | 6 | 0 | 80 | 2 | 4 |

Predeclared primary two-entity deltas (`bind − control`): **`+3, −4, −1`**
by seed; **`−4` EN, `+2` ID** overall. Pooled slices across all 3 seeds
(repeated items across seeds are not independent trials):

| Slice (3 seeds pooled) | Control single | Bind single | Control two-entity | Bind two-entity | Control/Bind four-way | Control/Bind two-const |
|---|---:|---:|---:|---:|---:|---:|
| **Primary all** (`/312`; `/624`) | 9 | 26 | 18 | 16 | 0 / 0 | 259 / 244 |
| Primary EN (`/156`; `/312`) | 6 | 10 | 15 | 11 | 0 / 0 | 123 / 119 |
| Primary ID (`/156`; `/312`) | 3 | 16 | 3 | 5 | 0 / 0 | 136 / 125 |
| `transfer_object` (`/96`; `/192`) | 2 | 5 | 6 | 5 | 0 / 0 | 72 / 78 |
| `transfer_amount_seen_pairs` (`/60`; `/120`) | 2 | 7 | 2 | 4 | 0 / 0 | 55 / 45 |
| `transfer_amount_novel_pairs` (`/60`; `/120`) | 3 | 11 | 2 | 4 | 0 / 0 | 55 / 46 |
| `transfer_cooking_ing` (`/48`; `/96`) | 2 | 0 | 6 | 1 | 0 / 0 | 39 / 41 |
| `transfer_cooking_dur` (`/48`; `/96`) | 0 | 3 | 2 | 2 | 0 / 0 | 38 / 34 |
| **Familiar templates** (`/96`; `/192`) | 4 | 16 | 8 | 10 | 0 / 0 | 83 / 78 |
| `familiar_object` (`/48`; `/96`) | 2 | 5 | 2 | 3 | 0 / 0 | 44 / 40 |
| `familiar_amount` (`/48`; `/96`) | 2 | 11 | 6 | 7 | 0 / 0 | 39 / 38 |

Single-entity restatement showed a seed-0 gain (`18/104` vs `0/104` primary;
`10/32` vs `0/32` familiar) that did **not** replicate on seeds 1–2 (`2` vs `4`,
`6` vs `5` primary). Two-entity binding stayed near zero across every slice,
including familiar templates (`10/192` vs `8/192`).

## External regressions — L0, dev-only (3 seeds pooled)

| Benchmark | Control | Bind |
|---|---:|---:|
| `SPEC-IMM-S` EN order (`verb` / `color`, `/96`) | 96 / 95 | 96 / 96 |
| `SPEC-IMM-S` ID order (`verb` / `color`, `/96`) | 94 / 82 | 94 / 80 |
| `SPEC-IMM-S` recall EN (`single` / `first` / `second` / `four`, `/48`) | 3 / 1 / 0 / 0 | 5 / 2 / 4 / 0 |
| `SPEC-IMM-S` recall ID (`single` / `first` / `second` / `four`, `/48`) | 4 / 0 / 4 / 0 | 0 / 0 / 0 / 0 |
| Stage A fresh primary BOS (`EN + ID`, `/384`) | 11 + 21 = 32 | 12 + 21 = 33 |
| `SPEC-IMM-Q` `copy` (`both` / `pos`, `/120`) | 5 / 76 | 2 / 82 |
| `SPEC-IMM-Q` `order` (`both` / `pos`, `/120`) | 10 / 69 | 18 / 63 |
| `SPEC-IMM-Q` `reference` (`both` / `pos`, `/120`) | 6 / 84 | 24 / 100 |
| `SPEC-IMM-Q` `retrieve` (`both` / `four`, `/96`, `/48`) | 2 / 0 | 4 / 0 |
| `SPEC-IMM-Q` `compare` (`both` / `four`, `/96`, `/48`) | 0 / 0 | 0 / 0 |

Bilingual word order remained strong overall (`96/96`, `96/96`, `94/96`, `80/96`),
with one seed (`bind_1` ID `color`) at `25/32`, one item below the `26/32` floor.

## Post-hoc diagnostic: did `bind` even learn its own training slots?

Evaluating the exact 288 `bind` training passages (next-token choice between
the passage's stated value and its paired alternative) at step 512 on CPU:

| Seed & arm | `single_object` `/64` | `single_amount` `/80` | `two_object` `/64` | `two_amount` `/80` |
|---|---:|---:|---:|---:|
| `s0 control` | 24 | 43 | 31 | 39 |
| `s0 bind` | **47** | **54** | 35 | 40 |
| `s1 control` | 21 | 46 | 30 | 40 |
| `s1 bind` | **47** | **56** | 33 | 42 |
| `s2 control` | 24 | 39 | 30 | 39 |
| `s2 bind` | **39** | **53** | 32 | 45 |

Across all 3 seeds, `bind` only reached **`52.1%` (`100/192`) on `two_object`**
and **`52.9%` (`127/240`) on `two_amount`** on its **own exact training
passages**, despite step-512 passage NLL falling to `0.53–0.55` (because the
predictable non-target template tokens account for ~94% of passage tokens while
the single binding target token stays near chance). Meanwhile, `bind` *did*
begin separating on single-entity training slots (`69.3%` `single_object`,
`67.9%` `single_amount`), consistent with an incomplete early induction phase.

## Implication

1. **This is an acquisition-regime failure, not proof that `Dense-Small`
   cannot bind.** Because the reversible two-entity training passages cannot
   be solved by static actor/frame memorization, 512 updates (~22–23 exposures
   per passage, ~22% share, 12k vocab with ~79% unused tied embeddings) was not
   enough optimization/signal for `Dense-Small` to cross the induction-head
   acquisition threshold even on the training set itself.
2. **Do not claim transfer or add more complex numerical/cooking templates
   until training-set acquisition itself crosses >90% on reversible pairs.**
3. **Next discriminating test:** isolate *why* reversible two-entity binding
   stalled at 52% on training passages — test either (a) **representation
   capacity ([Roadmap B](../2026-12-31-learning-foundation-roadmap.md))**:
   whether the 12k tied vocab (79% unused rows) and 512-step horizon are
   preventing induction-head emergence on reversible copying/binding, or (b)
   a **controlled acquisition diagnostic** (longer horizon / higher binding
   signal share / matched smaller vocab) checking whether `Dense-Small` first
   crosses the reversible-binding phase transition on training passages and
   whether transfer follows once acquisition succeeds.

## Local artifacts & reproduction

Run `.venv/bin/python scripts/immersion_restatement.py preflight`,
`run --device mps` (or `--device cpu`), and `report`. L1/L2 tests:
`.venv/bin/python -m pytest -q tests/spec_immersion_restatement.py` (5 passed).
Local artifacts under `artifacts/immersion_restatement/` (gitignored):

| Run | `step_512.pt` SHA-256 |
|---|---|
| `control_0` | `0bb2c64d1b121c11d6d6dc34aafbbca331a188dad441e6250f24be7342b5945f` |
| `bind_0` | `11098f312d84d0263e4723ff23f47f40f600f6e642cc57f004773390bd06ea86` |
| `control_1` | `2b1217d427e6854b70c66fb5d65e86d1f06463541fd0aec17e8ce853f8dbef71` |
| `bind_1` | `1e64637dbbbed5185342993bf996f2fc241c88eec109166707b557b03fa702b3` |
| `control_2` | `171361ac956c8e53b9ff7780a294b8c6b7801024fb960f1df44f94d00aab90f6` |
| `bind_2` | `36f14d018f9fcd4c7d1c7583b73b53774eb40aac04ea65e50853e1a207a173c0` |
